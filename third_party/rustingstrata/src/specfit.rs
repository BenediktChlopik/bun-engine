//! bun-engine: the draft choice of SpecFit (arXiv 2610.15417). Pure CPU code.
//! `select` is the paper's algorithm 1 on a tree; the engine does **not** use it, it has no tree verification and no
//! prediction of a draft's experts. With `STRATA_SPECFIT=1` the engine uses the chain form (`Costs`): of the drafter's
//! chain, verify the length with the most expected tokens per measured second (experts count only through that time).

/// A drafted token below `parent` (`None`: below the root, the token already decided).
pub struct Node {
    pub parent: Option<usize>,
    /// Product of the draft probabilities from the root to this token.
    pub p: f64,
    /// The experts it is expected to use, one bit per (layer, expert).
    pub experts: Vec<u64>,
}

/// Seconds (or any unit) of a verify step: `b[n]` for `n` drafts plus `beta` per different expert.
pub struct Latency<'a> {
    pub b: &'a [f64],
    pub beta: f64,
}

/// The subtree with the most expected tokens per unit of time, as node numbers. Exact: every subtree that keeps each
/// node's parent, at most `b.len() - 1` drafts. Parents come before children; at most 24 nodes (the paper uses 18).
/// Ties: more expected tokens, fewer experts, fewer drafts, then the smaller node numbers.
pub fn select(pool: &[Node], root: &[u64], lat: &Latency) -> Vec<usize> {
    let n = pool.len();
    assert!(n <= 24, "specfit: {n} nodes, at most 24");
    assert!(pool.iter().enumerate().all(|(i, v)| v.parent.is_none_or(|p| p < i)), "specfit: parents come first");
    let most = lat.b.len().saturating_sub(1);
    let words = pool.iter().map(|v| v.experts.len()).chain([root.len()]).max().unwrap_or(0);
    let mut union = vec![0u64; words];
    // (tokens per time, tokens, experts, drafts, nodes)
    let mut best: Option<(f64, f64, u32, usize, Vec<usize>)> = None;
    for mask in 0u32..1 << n {
        let k = mask.count_ones() as usize;
        let ids = || (0..n).filter(move |i| mask >> i & 1 == 1);
        if k > most || ids().any(|i| pool[i].parent.is_some_and(|p| mask >> p & 1 == 0)) {
            continue;
        }
        union.fill(0);
        union.iter_mut().zip(root).for_each(|(u, x)| *u = *x);
        for i in ids() {
            union.iter_mut().zip(&pool[i].experts).for_each(|(u, x)| *u |= *x);
        }
        let f: u32 = union.iter().map(|w| w.count_ones()).sum();
        let r = 1.0 + ids().map(|i| pool[i].p).sum::<f64>();
        let rate = r / (lat.b[k] + lat.beta * f as f64);
        let nodes: Vec<usize> = ids().collect();
        let better = best.as_ref().is_none_or(|(br, bt, bf, bk, bn)| {
            rate > *br || rate == *br && (r > *bt || r == *bt && (f < *bf || f == *bf && (k < *bk || k == *bk && nodes < *bn)))
        });
        if better {
            best = Some((rate, r, f, k, nodes));
        }
    }
    best.map_or_else(Vec::new, |b| b.4)
}

/// The probability of the best of `scores` (logits): softmax at the maximum.
pub fn top_share(scores: &[f32]) -> f64 {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = scores.iter().map(|&s| f64::from(s - max).exp()).sum();
    if sum > 0.0 { 1.0 / sum } else { 0.0 }
}

/// How many drafts of a chain to verify: `p` their probabilities one after the other, `time[n]` what a verify with `n`
/// drafts takes (`None`: not measured). The whole chain while its own time is unknown. Ties: the shorter one.
pub fn chain_cut(p: &[f64], time: &[Option<f64>]) -> usize {
    if time.get(p.len()).copied().flatten().is_none() {
        return p.len();
    }
    let (mut mass, mut tokens, mut best) = (1.0, 1.0, (0, f64::NEG_INFINITY));
    for n in 0..=p.len() {
        if n > 0 {
            mass *= p[n - 1];
            tokens += mass;
        }
        if let Some(t) = time[n].filter(|&t| t > 0.0) {
            if tokens / t > best.1 {
                best = (n, tokens / t);
            }
        }
    }
    best.0
}

/// Longest chain whose time is kept.
const MOST: usize = 16;

/// Times of verify steps by their number of drafts, for `chain_cut`.
#[derive(Default)]
pub struct Costs {
    mean: [f64; MOST + 1],
    seen: [u32; MOST + 1],
    steps: u32,
}

impl Costs {
    /// The first time of a length is not kept: the backend records its launches then.
    pub fn add(&mut self, drafts: usize, seconds: f64) {
        let Some(seen) = self.seen.get_mut(drafts) else { return };
        match *seen {
            0 => {}
            1 => self.mean[drafts] = seconds,
            _ => self.mean[drafts] += 0.2 * (seconds - self.mean[drafts]),
        }
        *seen = seen.saturating_add(1);
    }

    /// Drafts to verify out of `p.len()`. Every 8th step takes another length in turn, so that its time gets known.
    pub fn choose(&mut self, p: &[f64]) -> usize {
        self.steps = self.steps.wrapping_add(1);
        if self.steps % 8 == 0 {
            return (self.steps / 8) as usize % (p.len() + 1);
        }
        let time: Vec<Option<f64>> = (0..=p.len()).map(|n| (self.seen.get(n).copied().unwrap_or(0) > 1).then(|| self.mean[n])).collect();
        chain_cut(p, &time)
    }
}

/// Depth of `node`: 1 below the root.
pub fn depth(pool: &[Node], node: usize) -> usize {
    std::iter::successors(Some(node), |&i| pool[i].parent).count()
}

/// The paper's stop rule after drafting level `level`: draft one more level only if the choice reaches this one.
pub fn draft_deeper(pool: &[Node], chosen: &[usize], level: usize) -> bool {
    chosen.iter().any(|&i| depth(pool, i) == level)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(parent: Option<usize>, p: f64, experts: u64) -> Node {
        Node { parent, p, experts: vec![experts] }
    }

    const B: [f64; 4] = [10.0, 10.0, 10.0, 10.0];

    #[test]
    fn shared_experts_beat_a_likelier_guess() {
        // node 1 is likelier but needs four new experts, node 0 reuses the root's
        let pool = [node(None, 0.5, 0b0001), node(None, 0.6, 0b11110)];
        assert_eq!(select(&pool, &[0b0001], &Latency { b: &B, beta: 5.0 }), vec![0]);
        assert_eq!(select(&pool, &[0b0001], &Latency { b: &B, beta: 0.0 }), vec![0, 1]);
    }

    #[test]
    fn a_child_needs_its_parent() {
        let pool = [node(None, 0.1, 0b1110), node(Some(0), 0.09, 0b0001)];
        let s = select(&pool, &[0b0001], &Latency { b: &B, beta: 100.0 });
        assert!(s.is_empty(), "{s:?}");
        assert_eq!(select(&pool, &[0b0001], &Latency { b: &B, beta: 0.0 }), vec![0, 1]);
    }

    #[test]
    fn no_more_drafts_than_the_latency_table() {
        let pool = [node(None, 0.9, 0), node(None, 0.8, 0), node(None, 0.7, 0)];
        assert_eq!(select(&pool, &[1], &Latency { b: &[10.0, 10.0], beta: 0.0 }), vec![0]);
        assert!(select(&[], &[1], &Latency { b: &B, beta: 1.0 }).is_empty());
    }

    #[test]
    fn probability_of_the_best() {
        assert!((top_share(&[1.0, 1.0]) - 0.5).abs() < 1e-9);
        assert!(top_share(&[50.0, 1.0, 1.0]) > 0.999);
    }

    #[test]
    fn a_chain_is_cut_where_more_does_not_pay() {
        let t = |x: &[f64]| x.iter().map(|&v| Some(v)).collect::<Vec<_>>();
        assert_eq!(chain_cut(&[0.9, 0.9], &t(&[10.0, 11.0, 12.0])), 2);
        assert_eq!(chain_cut(&[0.05, 0.9], &t(&[10.0, 14.0, 18.0])), 0, "an unlikely first draft");
        assert_eq!(chain_cut(&[0.9, 0.05], &t(&[10.0, 11.0, 15.0])), 1);
        assert_eq!(chain_cut(&[0.05], &[Some(10.0), None]), 1, "unknown: keep it and measure it");
        assert_eq!(chain_cut(&[], &[Some(10.0)]), 0);
    }

    #[test]
    fn a_chain_cut_is_the_tree_choice_on_a_chain() {
        let b = [10.0, 12.0, 15.0, 19.0];
        let time: Vec<_> = b.iter().map(|&v| Some(v)).collect();
        for p in [[0.9, 0.9, 0.9], [0.3, 0.9, 0.9], [0.99, 0.2, 0.9], [0.05, 0.05, 0.05]] {
            let pool = [node(None, p[0], 0), node(Some(0), p[0] * p[1], 0), node(Some(1), p[0] * p[1] * p[2], 0)];
            assert_eq!(select(&pool, &[], &Latency { b: &b, beta: 0.0 }).len(), chain_cut(&p, &time), "{p:?}");
        }
    }

    #[test]
    fn times_are_learned_and_other_lengths_tried() {
        let mut c = Costs::default();
        for _ in 0..3 {
            c.add(0, 10.0);
            c.add(1, 30.0);
        }
        c.add(99, 1.0); // out of range: ignored
        let chosen: Vec<usize> = (0..16).map(|_| c.choose(&[0.5])).collect();
        assert_eq!(chosen[0], 0, "a draft that triples the time does not pay");
        assert!(chosen.contains(&1), "tried now and then: {chosen:?}");
    }

    #[test]
    fn stop_rule() {
        let pool = [node(None, 0.9, 0), node(Some(0), 0.5, 0)];
        assert_eq!(depth(&pool, 1), 2);
        assert!(draft_deeper(&pool, &[0, 1], 2));
        assert!(!draft_deeper(&pool, &[0], 2));
    }
}
