//! The decode driver of a loaded LM: every family decodes through its
//! onboarded [`mummu::onboard::Graph`], with the captured (replayed) static
//! step when auto's race measured it faster and the graph is capturable as
//! placed ([`mummu::capture::applies`]), the ordinary graph runner otherwise.
//! No family gets a branch beyond "which graph".

use burn::tensor::Device;
use mummu::decode::{Generated, OnToken, SamplerOptions};

use crate::engine::AnyLm;

impl AnyLm {
    /// The onboarded graph this LM decodes through.
    pub(crate) fn graph(&self) -> &mummu::onboard::Graph {
        match self {
            Self::Qwen2(m) => m.onboarded(),
            Self::Qwen3(m) => m.onboarded(),
            Self::Lfm2(m) => m.onboarded(),
            Self::Olmoe(m) => m.onboarded(),
            Self::Qwen35(m) => m.onboarded(),
        }
    }

    /// [`Self::graph`], for the tuner. Never optional: a family added here
    /// has no way to decline being tuned.
    pub(crate) fn graph_mut(&mut self) -> &mut mummu::onboard::Graph {
        let _ = self.graph(); // built on first use
        match self {
            Self::Qwen2(m) => m.graph.get_mut(),
            Self::Qwen3(m) => m.graph.get_mut(),
            Self::Lfm2(m) => m.graph.get_mut(),
            Self::Olmoe(m) => m.graph.get_mut(),
            Self::Qwen35(m) => m.graph.get_mut(),
        }
        .expect("just built")
    }

    pub(crate) async fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        opts: &SamplerOptions,
        device: &Device,
        reuse: Option<&mummu::reuse::Store>,
        on_token: impl OnToken,
        constraint: Option<&mut dyn mummu::constrain::Constraint>,
    ) -> Result<Generated, String> {
        // On the stream the weights were loaded on, whichever thread this
        // request got (`mummu::home`).
        mummu::home::HOME
            .poll_on(async { decode_captured(self.graph(), prompt_ids, max_tokens, opts, device, reuse, on_token, constraint).await })
            .await
    }
}

/// Decode with the step captured and replayed (`mummu::capture`) where that
/// applies, and on the ordinary path everywhere else.
///
/// It applies to a model wholly on the accelerator: there a decode token is
/// a thousand-odd kernel launches whose CPU-side cost the replay removes.
/// The host keeps the ordinary path — no launches to save, and its fused
/// kernels are what make CPU decode fast. A model split across devices is
/// not capturable (`static_capturable` says no) and falls back here.
#[allow(clippy::too_many_arguments)]
async fn decode_captured<M: mummu::capture::StaticDecode + Sync>(
    m: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &Device,
    reuse: Option<&mummu::reuse::Store>,
    on_token: impl OnToken,
    constraint: Option<&mut dyn mummu::constrain::Constraint>,
) -> Result<Generated, String> {
    let req = mummu::capture::DecodeRequest {
        prompt_ids,
        max_tokens,
        opts,
        device,
        mode: mummu::capture::step_mode(),
    };
    if mummu::backend::is_flex(device) || !mummu::capture::applies(m, &req) {
        return mummu::models::generate_reusing(m, reuse, prompt_ids, max_tokens, opts, device, on_token, constraint).await;
    }
    // A graph replays on the stream of the thread that recorded it, so the
    // whole generation stays on this thread. Boxed: the captured driver's
    // state would otherwise sit inline in every request's future.
    mummu::capture::on_this_thread(Box::pin(mummu::capture::generate_reusing(m, req, reuse, on_token, constraint))).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu::models::{lfm2, olmoe, qwen2, qwen3, qwen35};

    const FAMILIES: usize = 5;

    /// One index per served family: a new [`AnyLm`] variant does not compile
    /// here until it has a toy below, and so is tuned by the test.
    fn family(lm: &AnyLm) -> usize {
        match lm {
            AnyLm::Qwen2(_) => 0,
            AnyLm::Qwen3(_) => 1,
            AnyLm::Lfm2(_) => 2,
            AnyLm::Olmoe(_) => 3,
            AnyLm::Qwen35(_) => 4,
        }
    }

    fn toys(d: &Device) -> Vec<AnyLm> {
        vec![
            AnyLm::Qwen2(qwen2::toy_for_tests(32, d)),
            AnyLm::Qwen3(qwen3::toy_for_tests(d)),
            AnyLm::Lfm2(lfm2::toy_for_tests(d)),
            AnyLm::Olmoe(olmoe::toy_for_tests(d)),
            AnyLm::Qwen35(qwen35::toy_for_tests(d)),
        ]
    }

    /// Every served family is tuned by the one tuner, on the graph it
    /// decodes with: untuned weights queue the full tune; tuned ones get it
    /// applied (the host pools only `tune_graph` sets) to that same graph.
    #[test]
    fn every_served_family_goes_through_tune_graph() {
        let device = mummu::backend::cpu_device();
        let prompt = vec![3u32, 14, 15, 9, 26, 5];
        mummu::persist::set_dir(std::env::temp_dir().join(format!("mummu-serve-tune-{}", std::process::id())));
        let mut seen = [false; FAMILIES];
        for mut lm in toys(&device) {
            let f = family(&lm);
            seen[f] = true;
            let id = format!("serve-toy-{f}-{}", std::process::id());
            let mut queued = false;
            crate::engine::tune_loaded(&mut lm, &id, prompt.clone(), &device, || queued = true).expect("untuned");
            assert!(queued, "family {f}: untuned weights queue the full tune");
            assert!(lm.graph().pool.read().unwrap().is_none(), "family {f}: and serve untuned meanwhile");
            // What the background thread does with its own copy.
            mummu::auto::tune_graph(lm.graph_mut(), &id, prompt.clone(), &device).expect("tune");
            assert!(mummu::auto::knobs_cached(&format!("graph-{id}")), "family {f}: the tune is cached");
            // The next load: the same weights id, a fresh graph.
            let mut next = toys(&device).swap_remove(f);
            crate::engine::tune_loaded(&mut next, &id, prompt.clone(), &device, || panic!("family {f}: already tuned")).expect("tuned");
            assert!(next.graph().pool.read().unwrap().is_some(), "family {f}: tune_graph ran on the served graph");
        }
        assert_eq!(seen, [true; FAMILIES], "a served family has no toy here");
    }
}
