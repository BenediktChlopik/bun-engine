//! bun-engine: the draft tree choice of SpecFit (arXiv 2610.15417, algorithm 1). **Not wired into the engine**: it has no
//! tree verification and no prediction of a draft's experts yet. Pure CPU code.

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
    fn stop_rule() {
        let pool = [node(None, 0.9, 0), node(Some(0), 0.5, 0)];
        assert_eq!(depth(&pool, 1), 2);
        assert!(draft_deeper(&pool, &[0, 1], 2));
        assert!(!draft_deeper(&pool, &[0], 2));
    }
}
