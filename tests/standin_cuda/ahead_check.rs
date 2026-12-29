//! What the engine computes for a prompt whose start it read ahead (patch 44), against the same prompt read in one go and against one read in
//! the same pieces without any thinking before it. Copy it to examples/ of the engine's source (runs/rusting/src), build it there with
//! "cargo build --release --example ahead_check", then: tests/standin_cuda/run.py scores PROGRAM. About 20 minutes.
//! "from the same pieces by 0" = going back to the kept state and reading on from there is exact, also after another chat had the slot.
use rusting_strata::{ahead, backend, gguf::Gguf, gpu_model::GpuModel, model::Model};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let ns: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(1);
    let g = Gguf::open(a[1].as_ref())?;
    let m = Model::load(&g)?;
    let mut gm = GpuModel::load_split_auto(&m, vec![backend::open(Some("cuda"), 0)?], 1024, 64, &[256 << 20], None, 0, ns, None)?;
    gm.cache_ram = 1 << 30;
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut text = |n: usize| -> Vec<u32> { (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; 33 + (seed % 3000) as u32 }).collect() };
    let (h, t, r, n, other) = (text(75), text(90), text(150), text(9), text(80));
    let cat = |p: &[&[u32]]| p.concat();
    let read = |gm: &mut GpuModel, p: &[u32], query: bool| -> anyhow::Result<(Vec<f32>, usize)> { gm.query = query; gm.prefill_cached(p, 0, p.len() - 1) };
    let last = cat(&[&h, &r, &n, &[40]]);
    let mut show = vec![];
    let mut done = |name: &str, x: (Vec<f32>, usize)| { println!("{name}: {} of {} known", x.1, last.len()); show.push((name.to_string(), x.0)); };
    let fresh = |gm: &mut GpuModel, k: u32| { gm.owner = k as u64; };
    fresh(&mut gm, 1);
    let x = read(&mut gm, &last, true)?; done("cold", x);
    // The same places where a piece ends, no thinking ever there: h, h + r, all.
    fresh(&mut gm, 2);
    read(&mut gm, &cat(&[&h, &[41]]), true)?;
    read(&mut gm, &cat(&[&h, &r, &[42]]), false)?;
    let x = read(&mut gm, &last, true)?; done("same pieces, no thinking", x);
    // With thinking: three requests of a turn, then ahead.
    let turn = |gm: &mut GpuModel| -> anyhow::Result<()> {
        read(gm, &cat(&[&h, &[41]]), true)?;
        for k in [30, 60, 90] { read(gm, &cat(&[&h, &t[..k], &[41]]), false)?; }
        Ok(())
    };
    let plan = cat(&[&h, &r, &[42]]);
    fresh(&mut gm, 3);
    turn(&mut gm)?;
    println!("  known before: {}", gm.known_prefix(&plan, 3));
    read(&mut gm, &plan, false)?;
    let x = read(&mut gm, &last, true)?; done("read ahead", x);
    // Another chat took the slot first.
    fresh(&mut gm, 4);
    turn(&mut gm)?;
    gm.owner = 5;
    read(&mut gm, &cat(&[&other, &[41]]), true)?;
    gm.owner = 4;
    let y = gm.prefill_cached(&plan, 0, plan.len() - 1)?;
    println!("  went on from {} after another chat", y.1);
    let x = read(&mut gm, &last, true)?; done("read ahead behind another chat", x);
    // Ended behind the first piece, another chat, then on.
    fresh(&mut gm, 6);
    turn(&mut gm)?;
    let mut k = 0;
    let e = gm.prefill_cached_with(&plan, 0, plan.len() - 1, &mut |g| { k += 1; if k > 1 && g.may_stop() { Err(ahead::Asked.into()) } else { Ok(()) } }).map(|_| ());
    println!("  ended: {:?}, known {}", e.err().map(|e| e.to_string()), gm.known_prefix(&plan, 6));
    gm.owner = 7;
    read(&mut gm, &cat(&[&other, &[41]]), true)?;
    gm.owner = 6;
    let y = gm.prefill_cached(&plan, 0, plan.len() - 1)?;
    println!("  went on from {}", y.1);
    let x = read(&mut gm, &last, true)?; done("read ahead, ended once", x);
    // The guess was wrong: the thinking is still there.
    fresh(&mut gm, 8);
    turn(&mut gm)?;
    read(&mut gm, &plan, false)?;
    let y = read(&mut gm, &cat(&[&h, &t, &n, &[40]]), true)?;
    fresh(&mut gm, 9);
    let z = read(&mut gm, &cat(&[&h, &t, &n, &[40]]), true)?;
    let d = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    println!("wrong guess: {} known, differs from cold by {:.6}", y.1, d(&y.0, &z.0));
    let top = show[0].1.iter().fold(0f32, |m, x| m.max(x.abs()));
    for (name, l) in &show { println!("{name}: differs from cold by {:.6}, from the same pieces by {:.6} (largest score {top:.3})", d(l, &show[0].1), d(l, &show[1].1)); }
    Ok(())
}
