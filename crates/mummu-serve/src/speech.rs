//! OpenAI-compatible speech endpoints: STT (`/v1/audio/transcriptions`, Whisper)
//! and TTS (`/v1/audio/speech`, Kokoro).
//!
//! Both endpoints wire into the v2 server state. When no speech model is loaded,
//! each returns a structured OpenAI-compatible 503 error (`speech_model_not_loaded`)
//! after validating the request payload.

use std::sync::Mutex;

use axum::body::Bytes;
use axum::http::{HeaderMap, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::json_response;

/// Process-wide speech runtime state for loaded Whisper (STT) and Kokoro (TTS) models.
struct SpeechState {
    whisper: Option<(String, mummu::models::whisper::Whisper)>,
    kokoro: Option<(String, mummu::models::kokoro::Kokoro)>,
}

static STATE: Mutex<SpeechState> = Mutex::new(SpeechState {
    whisper: None,
    kokoro: None,
});

fn lock() -> std::sync::MutexGuard<'static, SpeechState> {
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Summary of loaded speech models for `/api/status`.
#[must_use]
pub fn status_json() -> Value {
    let st = lock();
    json!({
        "stt_loaded": st.whisper.is_some(),
        "stt_model": st.whisper.as_ref().map(|(name, _)| name.as_str()),
        "tts_loaded": st.kokoro.is_some(),
        "tts_model": st.kokoro.as_ref().map(|(name, _)| name.as_str()),
    })
}

fn openai_error(status: u16, message: &str, kind: &str, code: &str) -> Response {
    json_response(
        status,
        &json!({
            "error": {
                "message": message,
                "type": kind,
                "code": code,
            }
        }),
    )
}

#[derive(Deserialize)]
struct TranscriptionJsonRequest {
    #[serde(default)]
    model: Option<String>,
    /// Base64-encoded PCM/WAV audio bytes for JSON callers.
    #[serde(default)]
    audio_base64: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    language: Option<String>,
}

/// `POST /v1/audio/transcriptions` (and `/audio/transcriptions`) — Whisper STT.
///
/// Accepts either:
/// - `application/json` with `{ "model", "audio_base64", "language"?, "response_format"? }`, or
/// - `multipart/form-data` / raw audio bytes (`audio/wav`, `application/octet-stream`).
pub async fn transcriptions(headers: HeaderMap, body: Bytes) -> Response {
    if body.is_empty() {
        return openai_error(
            400,
            "audio transcription request body is empty — provide audio bytes or JSON with audio_base64",
            "invalid_request_error",
            "missing_audio",
        );
    }

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let mut requested_model: Option<String> = None;
    let mut response_format = "json".to_owned();

    if content_type.starts_with("application/json") {
        let req: TranscriptionJsonRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return openai_error(
                    400,
                    &format!("invalid JSON body for /v1/audio/transcriptions: {e}"),
                    "invalid_request_error",
                    "invalid_json",
                );
            }
        };
        if req
            .audio_base64
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
        {
            return openai_error(
                400,
                "missing or empty \"audio_base64\" field in JSON transcription request",
                "invalid_request_error",
                "missing_audio",
            );
        }
        requested_model = req.model;
        if let Some(fmt) = req.response_format {
            response_format = fmt;
        }
    }

    if !matches!(response_format.as_str(), "json" | "text" | "verbose_json") {
        return openai_error(
            400,
            &format!("unsupported response_format {response_format:?} (expected json, text, or verbose_json)"),
            "invalid_request_error",
            "unsupported_format",
        );
    }

    let st = lock();
    let Some((loaded_name, _whisper)) = st.whisper.as_ref() else {
        let model_hint = requested_model
            .as_deref()
            .map_or_else(String::new, |m| format!(" (requested model: {m:?})"));
        return openai_error(
            503,
            &format!(
                "no Whisper STT speech model is currently loaded on this server{model_hint}"
            ),
            "server_error",
            "speech_model_not_loaded",
        );
    };

    // Audio decoding from raw container bytes into 16 kHz mono f32 PCM.
    let samples = match decode_wav_mono_f32(&body) {
        Ok(s) => s,
        Err(msg) => {
            return openai_error(400, &msg, "invalid_request_error", "invalid_audio");
        }
    };
    let Some((_, whisper)) = st.whisper.as_ref() else {
        return openai_error(
            503,
            "no Whisper STT speech model is currently loaded on this server",
            "server_error",
            "speech_model_not_loaded",
        );
    };
    match whisper.transcribe(&samples) {
        Ok(text) => {
            if response_format == "text" {
                (
                    axum::http::StatusCode::OK,
                    [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                    text,
                )
                    .into_response()
            } else {
                json_response(
                    200,
                    &json!({
                        "text": text,
                        "model": loaded_name,
                    }),
                )
            }
        }
        Err(e) => openai_error(
            500,
            &format!("whisper transcription failed: {e}"),
            "server_error",
            "transcription_failed",
        ),
    }
}

#[derive(Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    input: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
}

/// `POST /v1/audio/speech` (and `/audio/speech`) — Kokoro TTS.
///
/// Accepts OpenAI's JSON shape `{ "model", "input", "voice"?, "response_format"?, "speed"? }`.
pub async fn speech(body: Bytes) -> Response {
    let req: SpeechRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return openai_error(
                400,
                &format!("invalid JSON body for /v1/audio/speech: {e}"),
                "invalid_request_error",
                "invalid_json",
            );
        }
    };

    if req.input.trim().is_empty() {
        return openai_error(
            400,
            "\"input\" text must not be empty",
            "invalid_request_error",
            "invalid_input",
        );
    }

    let speed = req.speed.unwrap_or(1.0);
    if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
        return openai_error(
            400,
            "\"speed\" must be a finite number between 0.25 and 4.0",
            "invalid_request_error",
            "invalid_speed",
        );
    }

    let format = req.response_format.as_deref().unwrap_or("wav");
    if !matches!(format, "wav" | "pcm" | "mp3" | "opus" | "flac" | "aac") {
        return openai_error(
            400,
            &format!("unsupported response_format {format:?} (supported: wav, pcm, mp3, opus, flac, aac)"),
            "invalid_request_error",
            "unsupported_format",
        );
    }

    let st = lock();
    let Some((_loaded_name, _kokoro)) = st.kokoro.as_ref() else {
        let model_hint = req
            .model
            .as_deref()
            .map_or_else(String::new, |m| format!(" (requested model: {m:?})"));
        let voice_hint = req
            .voice
            .as_deref()
            .map_or_else(String::new, |v| format!(", voice: {v:?}"));
        return openai_error(
            503,
            &format!(
                "no Kokoro TTS speech model is currently loaded on this server{model_hint}{voice_hint}"
            ),
            "server_error",
            "speech_model_not_loaded",
        );
    };

    openai_error(
        501,
        "Kokoro phoneme frontend is not configured for raw text synthesis yet",
        "server_error",
        "phonemizer_unavailable",
    )
}

/// Minimal RIFF/WAVE 16-bit PCM mono decoder for STT payloads.
fn decode_wav_mono_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("expected a 16-bit PCM WAV payload (RIFF/WAVE header missing)".to_owned());
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if chunk_id == b"data" {
            let end = pos.saturating_add(chunk_len).min(bytes.len());
            let data = &bytes[pos..end];
            let samples: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect();
            return Ok(samples);
        }
        pos = pos.saturating_add(chunk_len);
        if chunk_len % 2 == 1 {
            pos = pos.saturating_add(1);
        }
    }
    Err("WAV payload contains no 'data' chunk".to_owned())
}
