//! bun-engine: pictures on the GPU path, for comparing builds and settings, as `session_check` does for text: every line has a hash over the
//! logits' bits, the rows reused, and how far the logits are from the CPU's (`feed_prompt`), in percent of their range. Same lines, same
//! results. The pictures are drawn rows as big as the model's own words, so no projector is needed.
//! picture_check MODEL [CTX [CHUNK [DRAFTS [SLOTS]]]] with the STRATA_* switches of the engine; DYNAMIC=CAP as in `session_check`.
use rusting_strata::{backend, gguf::Gguf, gpu_model::GpuModel, model::{Model, State}, vision};

type Rows = Vec<Vec<f32>>;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (ctx, chunk, drafts, slots) = (num(2, 1024), num(3, 64), num(4, 0), num(5, 1));
    let auto = std::env::var("DYNAMIC").ok().and_then(|v| v.parse::<usize>().ok()).map(|cap| (chunk, cap));
    let g = Gguf::open(a[1].as_ref())?;
    let mut m = Model::load(&g)?;
    if let Some(d) = std::env::var_os("LOOPS") { m.set_loops(rusting_strata::loops::LoopAdapter::load(d.as_ref(), m.cfg.n_layer)?)?; }
    let pad = g.meta.get("qwen4exp.ple.image_token_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let (start, end) = (pad - 2, pad - 3);
    let mut gm = GpuModel::load_split_auto(&m, vec![backend::open(Some("cuda"), 0)?], ctx, chunk, &[256 << 20], None, drafts, slots, auto)?;
    gm.cache_ram = 1 << 30;

    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut draw = |n: usize| -> Vec<u32> { (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; 33 + (seed % 3000) as u32 }).collect() };
    let hash = |v: &[f32]| v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3));
    let best = |l: &[f32]| (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u32;
    let mut picture = |w: usize, h: usize| -> Rows {
        draw(2 * w * h).chunks(2).map(|t| m.embed(t[0]).iter().zip(m.embed(t[1])).map(|(x, y)| (x - y) * 0.7).collect()).collect()
    };
    let (small, twin, big, wide) = (picture(5, 3), picture(5, 3), picture(11, 10), picture(9, 2));
    let mut seed2 = 0xD1B54A32D192ED03u64;
    let mut text = |n: usize| -> Vec<u32> { (0..n).map(|_| { seed2 ^= seed2 << 13; seed2 ^= seed2 >> 7; seed2 ^= seed2 << 17; 33 + (seed2 % 3000) as u32 }).collect() };
    let (before, after, more, middle, alone) = (text(30), text(20), text(25), text(70), text(150));
    let one = [&before[..], &[start, pad, end], &after].concat();
    let next = [&one[..], &more].concat();
    let two = [&middle[..], &[start, pad, end], &after, &[start, pad, end], &more].concat();
    let grids = [(5, 3), (11, 10), (9, 2)];

    // One prompt with its pictures: read, then `n` words written. `keep` rows are kept for the next prompt, as the server does.
    let run = |gm: &mut GpuModel, name: &str, ids: &[u32], at: &[(usize, usize)], pics: &[Rows], keys: &[u64], keep_from_end: usize, n: usize| -> anyhow::Result<()> {
        let p = vision::expand_images(ids, start, end, pad, at)?;
        let keep = p.ids.len() - keep_from_end;
        let known = gm.cached_image_prefix(&p.cache_keys(keys), keep);
        let (l, reused) = gm.prefill_image_with(&p, pics, keys, keep, &mut |_| Ok(()))?;
        let mut st = State::new(&m.cfg);
        let mut want = vision::feed_prompt(&m, &mut st, &p, pics)?;
        let off = |l: &[f32], w: &[f32]| {
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            100.0 * l.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs())) / range
        };
        let (first, mut worst, mut sum) = (hash(&l), off(&l, &want), 0u64);
        for _ in 0..n {
            let t = best(&want);
            let l = gm.step(t)?;
            want = m.step(&mut st, t);
            worst = worst.max(off(&l, &want));
            sum = sum.rotate_left(1) ^ hash(&l);
        }
        println!("{name}: {} rows, {reused} reused{}, logits {first:016x}, then {sum:016x}, off by {worst:.2} %", p.ids.len(), if known > reused { " (MORE PROMISED)" } else { "" });
        Ok(())
    };
    let words = |gm: &mut GpuModel, name: &str| -> anyhow::Result<()> {
        let (l, reused) = gm.prefill_cached(&alone, 0, alone.len() - 1)?;
        println!("{name}: {} tokens, {reused} reused, logits {:016x}", alone.len(), hash(&l));
        Ok(())
    };
    words(&mut gm, "text before any picture")?;
    run(&mut gm, "a picture", &one, &grids[..1], &[small.clone()], &[1], 1, 6)?;
    run(&mut gm, "the same again", &one, &grids[..1], &[small.clone()], &[1], 1, 6)?;
    run(&mut gm, "the next turn", &next, &grids[..1], &[small.clone()], &[1], 1, 6)?;
    run(&mut gm, "another picture of that size", &one, &grids[..1], &[twin.clone()], &[2], 1, 6)?;
    run(&mut gm, "two pictures behind more text", &two, &grids[1..], &[big.clone(), wide.clone()], &[3, 4], 1, 6)?;
    words(&mut gm, "text after pictures")?;
    run(&mut gm, "the first picture once more", &one, &grids[..1], &[small.clone()], &[1], 1, 2)?;
    // Rows that are no step of their own: every expert runs on the card.
    run(&mut gm, "read at once", &two, &grids[1..], &[big.clone(), wide.clone()], &[], 1, 0)?;
    if slots > 1 {
        // A picture in slot 1 is read while slot 0 writes text; both go on. The same bits as alone.
        let (mut plain, mut mixed) = (vec![], vec![]);
        for both in [false, true] {
            for s in 0..slots { gm.erase_slot(s)?; }
            gm.use_slot(0);
            let mut t = best(&gm.prefill_cached(&alone, 0, alone.len() - 1)?.0);
            let mut said = vec![t];
            let p = vision::expand_images(&two, start, end, pad, &grids[1..])?;
            if !both { for _ in 0..12 { t = gm.step_rows(&[(0, t, false)])?[0].0; said.push(t); } }
            gm.use_slot(1);
            let l = gm.prefill_image_with(&p, &[big.clone(), wide.clone()], &[3, 4], p.ids.len() - 1, &mut |g| {
                if both && said.len() < 13 { t = g.step_rows(&[(0, t, false)])?[0].0; said.push(t); }
                Ok(())
            })?.0;
            let between = said.len() - 1;
            let mut bits = vec![hash(&l)];
            let mut u = best(&l);
            for _ in 0..6 {
                gm.use_slot(1);
                let l = gm.step(u)?;
                (u, _) = (best(&l), bits.push(hash(&l)));
                if both && said.len() < 13 { t = gm.step_rows(&[(0, t, false)])?[0].0; said.push(t); }
            }
            while said.len() < 13 { t = gm.step_rows(&[(0, t, false)])?[0].0; said.push(t); }
            if both { println!("a picture beside a chat that writes ({between} words while it was read): {}, {}",
                if bits == plain { "same bits" } else { "OTHER BITS" }, if said == mixed { "same words" } else { "OTHER WORDS" }); } else { (plain, mixed) = (bits, said); }
        }
        gm.use_slot(0);
    }
    Ok(())
}
