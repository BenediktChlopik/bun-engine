//! bun-engine: DraftBridge (arXiv 2612.23924) for a verifier that checks one chain, not a tree. The retrieval, the
//! scoring of paths and the gate follow the paper; where the paper verifies a tree, the likeliest chain of it is taken.
//! `gpu_model.rs` uses this with `STRATA_DRAFTBRIDGE=1`. Pure CPU code, and whatever it proposes is verified.

/// Lengths of the looked-up end of the text, the longest that is found counts.
pub const WIDTHS: [usize; 3] = [8, 6, 4];
/// Most tokens copied after a place (the paper's value for code).
pub const CAP: usize = 39;
/// Most places per query, the latest ones.
pub const PLACES: usize = 8;
/// A drafted token at least this likely stays in the chain.
pub const SURE: f64 = 0.5;
/// A path less likely than this is not followed.
pub const FLOOR: f64 = 0.05;
/// The gate: shortest match, drafting time against verify time, drafted rounds before it may act.
pub const GATE: (usize, f64, usize) = (6, 0.5, 3);

/// Where the last tokens of `text` + `tail` stand earlier in `text`: the index after each such place, latest first, for
/// the longest of `WIDTHS` (at least `least`) that is found at all.
pub fn places(text: &[u32], tail: &[u32], least: usize) -> Vec<usize> {
    let total = text.len() + tail.len();
    let at = |i: usize| if i < text.len() { text[i] } else { tail[i - text.len()] };
    let mut found: [Vec<usize>; 3] = Default::default();
    // `end < text.len()`: something follows the place
    for end in (1..text.len()).rev() {
        let mut n = 0;
        while n < WIDTHS[0] && n < end && n < total && text[end - 1 - n] == at(total - 1 - n) {
            n += 1;
        }
        for (list, w) in found.iter_mut().zip(WIDTHS) {
            if n >= w && w >= least && list.len() < PLACES {
                list.push(end);
            }
        }
        if found[0].len() == PLACES {
            break;
        }
    }
    found.into_iter().find(|l| !l.is_empty()).unwrap_or_default()
}

/// What follows place `end`, up to `CAP` tokens and before an end-of-answer token.
fn copy<'a>(text: &'a [u32], end: usize, eos: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
    text[end..].iter().copied().take(CAP).take_while(move |t| !eos.contains(t))
}

/// The tokens to verify after `root`: the drafter's chain `host` (with the probability `p` of each of its tokens) merged
/// with what followed the same words earlier in `text`. `host` comes back unchanged when nothing from the text is taken.
/// One thing is not the paper's: a tree verifies the drafter's token and the text's both, a chain must choose, so a
/// token the drafter holds for more likely than not (`SURE`) is never replaced.
pub fn chain(text: &[u32], root: u32, host: &[u32], p: &[f64], budget: usize, eos: &[u32]) -> Vec<u32> {
    let mut tail = vec![root];
    let mut paths: Vec<Vec<u32>> = Vec::new(); // without the root
    for b in 0..=host.len() {
        for end in places(text, &tail, WIDTHS[2]) {
            paths.push(host[..b].iter().copied().chain(copy(text, end, eos)).collect());
        }
        if let Some(&d) = host.get(b) {
            tail.push(d);
        }
    }
    let (mut out, mut mass, mut taken) = (Vec::new(), 1.0, false);
    while out.len() < budget {
        let at = out.len();
        let own = host.get(at).copied().filter(|_| host[..at] == out[..]);
        // the next token of every path that goes on from here, latest places first
        let next: Vec<u32> = paths.iter().filter(|q| q.len() > at && q[..at] == out[..]).map(|q| q[at]).collect();
        let experts = usize::from(own.is_some()) + usize::from(!next.is_empty());
        let score = |v: u32| {
            let drafter = if own == Some(v) { p.get(at).copied().unwrap_or(0.5) } else { 0.0 };
            let context = next.iter().filter(|&&x| x == v).count() as f64 / next.len().max(1) as f64;
            (drafter + context) / experts as f64
        };
        // ties: the drafter's token, then the latest place
        let mut best: Option<(u32, f64)> = None;
        for v in own.into_iter().chain(next.iter().copied()) {
            let q = score(v);
            if best.is_none_or(|(_, b)| q > b) {
                best = Some((v, q));
            }
        }
        if let Some(d) = own.filter(|_| p.get(at).copied().unwrap_or(0.0) >= SURE) {
            best = Some((d, score(d).max(p[at] / experts as f64)));
        }
        let Some((v, q)) = best else { break };
        mass *= q;
        if mass < FLOOR {
            break;
        }
        taken |= own != Some(v);
        out.push(v);
    }
    if taken { out } else { host.to_vec() }
}

/// The gate's candidate: after a match of at least `GATE.0` tokens at the root alone, the continuation that most places
/// share (ties: the latest), cut to `budget`.
pub fn alone(text: &[u32], root: u32, budget: usize, eos: &[u32]) -> Option<Vec<u32>> {
    let all: Vec<Vec<u32>> = places(text, &[root], GATE.0).into_iter().map(|e| copy(text, e, eos).collect()).collect();
    let count = |x: &Vec<u32>| all.iter().filter(|y| *y == x).count();
    let mut best: Option<&Vec<u32>> = None;
    for x in &all {
        if best.is_none_or(|b| count(x) > count(b)) {
            best = Some(x);
        }
    }
    best.map(|x| x.iter().copied().take(budget).collect::<Vec<_>>()).filter(|x| !x.is_empty())
}

/// Times of the rounds of one request, for the gate.
#[derive(Default)]
pub struct Timings {
    draft: Vec<f64>,
    verify: Vec<f64>,
}

impl Timings {
    pub fn add(&mut self, draft: Option<f64>, verify: f64) {
        self.draft.extend(draft);
        self.verify.push(verify);
    }

    pub fn clear(&mut self) {
        self.draft.clear();
        self.verify.clear();
    }

    /// Is drafting dear enough to leave it out where the text already has a candidate?
    pub fn gate(&self) -> bool {
        let median = |v: &[f64]| {
            let mut v = v[v.len().saturating_sub(64)..].to_vec();
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        self.draft.len() >= GATE.2 && !self.verify.is_empty() && median(&self.draft) >= GATE.1 * median(&self.verify)
    }
}

/// How many rollback states to keep beside a draft head: `STRATA_SNAP_DRAFTS`, else 8 for DraftBridge, else none more
/// than `--mtp`. Without them a draft from the context is no longer than `--mtp`.
pub fn snapshots(asked: Option<&str>, bridge: bool) -> usize {
    asked.and_then(|v| v.parse().ok()).unwrap_or(if bridge { 8 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    // "1..8" stands twice, followed by 90.. and later by 80..
    const TEXT: [u32; 26] = [1, 2, 3, 4, 5, 6, 7, 90, 91, 92, 0, 1, 2, 3, 4, 5, 6, 7, 80, 81, 82, 0, 1, 2, 3, 4];

    #[test]
    fn the_longest_match_and_latest_first() {
        assert_eq!(places(&TEXT, &[4, 5, 6, 7], 4), vec![18, 7], "four tokens stand twice");
        assert_eq!(places(&TEXT, &[5, 6, 7], 4), vec![18], "eight tokens stand once");
        assert!(places(&TEXT, &[4, 5, 6, 7], 6).is_empty());
        assert!(places(&TEXT, &[99], 4).is_empty());
        assert!(places(&[], &[1, 2, 3, 4], 4).is_empty());
    }

    #[test]
    fn the_draft_picks_between_two_places() {
        // the drafter says 5 6 7 and then 90 or 80: the text goes on from the place that agrees
        let text = &TEXT[..25]; // ends with 1 2 3, root 4
        assert_eq!(chain(text, 4, &[5, 6, 7, 90], &[0.9, 0.9, 0.9, 0.9], 6, &[]), vec![5, 6, 7, 90, 91, 92]);
        assert_eq!(chain(text, 4, &[5, 6, 7, 80], &[0.9, 0.9, 0.9, 0.9], 6, &[]), vec![5, 6, 7, 80, 81, 82]);
    }

    #[test]
    fn the_drafter_alone_stays_as_it_is() {
        assert_eq!(chain(&TEXT, 50, &[60, 61], &[0.01, 0.01], 8, &[]), vec![60, 61]);
        assert_eq!(chain(&[], 4, &[5], &[0.9], 8, &[]), vec![5]);
    }

    #[test]
    fn budget_floor_and_end_of_answer() {
        let text = &TEXT[..25];
        assert_eq!(chain(text, 4, &[], &[], 2, &[]), vec![5, 6]);
        assert!(chain(text, 4, &[], &[], 0, &[]).is_empty());
        assert_eq!(chain(&[1, 2, 3, 4, 5, 9, 1, 2, 3], 4, &[], &[], 8, &[9]), vec![5], "nothing past the end of an answer");
        // a token the text does not know, with low probability, against two places that agree on another
        assert_eq!(chain(text, 4, &[55], &[0.2], 3, &[]), vec![5, 6, 7]);
        // a sure drafter keeps its token
        assert_eq!(chain(text, 4, &[55], &[0.99], 3, &[]), vec![55]);
    }

    #[test]
    fn the_gate() {
        let text = [9, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5];
        assert_eq!(alone(&text, 6, 2, &[]), Some(vec![7, 8]));
        assert_eq!(alone(&text, 6, 0, &[]), None);
        assert_eq!(alone(&text, 99, 4, &[]), None);
        let mut t = Timings::default();
        for _ in 0..3 {
            assert!(!t.gate());
            t.add(Some(2.0), 1.0);
        }
        assert!(t.gate());
        t.clear();
        for _ in 0..5 {
            t.add(Some(0.1), 1.0);
        }
        assert!(!t.gate());
    }

    #[test]
    fn states_to_keep() {
        assert_eq!((snapshots(None, false), snapshots(None, true), snapshots(Some("12"), false), snapshots(Some("x"), true)), (0, 8, 12, 8));
    }
}
