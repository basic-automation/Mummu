//! **Streaming a non-causal sequence model in windows**: emit output
//! after the first window instead of the whole sequence. Each window is
//! computed with `margin` steps of context on both sides, which are cropped;
//! windows start at `first` steps and double up to `max`, and a short tail
//! joins the last window. Any model whose output step depends on a bounded
//! neighbourhood of input steps (vocoders, conv decoders, non-causal
//! encoders run for latency) streams through this.

/// One window: compute steps `ctx`, keep `keep` (inside `ctx`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    pub ctx: std::ops::Range<usize>,
    pub keep: std::ops::Range<usize>,
}

/// The windows covering `steps`, in order.
#[must_use]
pub fn windows(steps: usize, first: usize, max: usize, margin: usize) -> Vec<Window> {
    let mut out = Vec::new();
    let (mut a, mut len) = (0, first.max(1));
    while a < steps {
        let b = if steps - a <= len + len / 2 { steps } else { a + len };
        out.push(Window { ctx: a.saturating_sub(margin)..(b + margin).min(steps), keep: a..b });
        a = b;
        len = (len * 2).min(max.max(1));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_tile_the_sequence() {
        for steps in [1, 7, 100, 1000] {
            let w = windows(steps, 10, 64, 3);
            assert_eq!(w.first().map(|w| w.keep.start), Some(0));
            assert!(w.windows(2).all(|p| p[0].keep.end == p[1].keep.start));
            assert_eq!(w.last().map(|w| w.keep.end), Some(steps));
            assert!(w.iter().all(|w| w.ctx.start <= w.keep.start && w.keep.end <= w.ctx.end));
        }
    }
}
