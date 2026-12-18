//! Which decode driver a loaded LM's generation runs on.
//!
//! Every family whose decode is the onboarded graph (qwen2, qwen3, lfm2)
//! decodes through that shared [`mummu::onboard::Graph`]: the captured
//! (replayed) static step when auto's race measured it faster with
//! identical tokens and the graph is capturable as placed
//! ([`mummu::capture::applies`]), the ordinary graph runner otherwise. No
//! family gets its own branch beyond "which graph". `OLMoE` keeps its pooled
//! path and qwen35 its own placed static step (it implements
//! [`mummu::capture::StaticDecode`] itself).

use burn::tensor::Device;
use mummu::decode::{Generated, OnToken, SamplerOptions};

use crate::engine::AnyLm;

impl AnyLm {
    /// The onboarded graph this LM decodes through, when its decode is the
    /// graph's.
    pub(crate) fn decode_graph(&self) -> Option<&mummu::onboard::Graph> {
        match self {
            Self::Qwen2(m) => Some(m.onboarded()),
            Self::Qwen3(m) => Some(m.onboarded()),
            Self::Lfm2(m) => Some(m.onboarded()),
            Self::Olmoe(_) | Self::Qwen35(_) => None,
        }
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
        if let Some(g) = self.decode_graph() {
            return decode_captured(g, prompt_ids, max_tokens, opts, device, reuse, on_token, constraint).await;
        }
        match self {
            Self::Qwen35(m) => decode_captured(m, prompt_ids, max_tokens, opts, device, reuse, on_token, constraint).await,
            Self::Olmoe(m) => {
                mummu::models::generate_reusing(m, reuse, prompt_ids, max_tokens, opts, device, on_token, constraint).await
            }
            Self::Qwen2(_) | Self::Qwen3(_) | Self::Lfm2(_) => unreachable!("graph families return above"),
        }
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

/// Decide the captured step for a graph-decoded LM (cached per weights ×
/// machine, so only a first load pays the race).
pub(crate) fn tune_static(lm: &AnyLm, tokenizer: &tokenizers::Tokenizer, weights: &std::path::Path, device: &Device) {
    // The host never takes the captured path (`decode_captured`), so it
    // never pays the race either.
    if mummu::backend::is_flex(device) {
        return;
    }
    let Some(g) = lm.decode_graph() else { return };
    let Ok(enc) = tokenizer.encode(mummu::auto::LM_SAMPLE_TEXT, false) else { return };
    match mummu::onboard::static_step::tune(g, &mummu::auto::file_id(weights), enc.get_ids(), 16, device) {
        Ok(v) => eprintln!("[mummu-serve] static decode step: {} {:?}", if v.on { "on" } else { "off" }, v.tok_s),
        Err(e) => eprintln!("[mummu-serve] static decode tune skipped: {e}"),
    }
}
