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

/// A rayon pool to run a model's work on (the tuned, pinned one from
/// [`crate::auto`]), or the caller's when unset. Every model that
/// implements [`crate::auto::AutoModel::set_pool`] holds one.
#[derive(Default, Clone)]
pub struct WorkPool(Option<std::sync::Arc<rayon::ThreadPool>>, std::sync::Arc<crate::flex::switches::Profile>);

impl WorkPool {
    /// Use `pool` from now on (None: the caller's).
    pub fn set(&mut self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        self.0 = pool;
    }

    /// The model's host-path picks, installed around every [`Self::run`].
    #[must_use]
    pub fn host(&self) -> &std::sync::Arc<crate::flex::switches::Profile> {
        &self.1
    }

    /// Run `f` on the pool.
    pub fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        let host = Some(std::sync::Arc::clone(&self.1));
        match &self.0 {
            Some(p) => {
                let stream = crate::home::current_stream();
                p.install(|| crate::home::on_stream(stream, || crate::flex::switches::scoped(host, f)))
            }
            None => crate::flex::switches::scoped(host, f),
        }
    }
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
