//! Runtime `.mummu` v2 capsule overlay endpoints (`/api/overlays`).
//!
//! Validates standalone `.mummu` capsule artifacts through [`mummu_format::MummuFile`]
//! and mounts/unmounts them onto an immutable base `.mummu` model via
//! [`mummu_format::OverlaySession`].

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Mutex;

use axum::body::Bytes;
use axum::response::Response;
use mummu_format::{Bridge, MummuFile, OverlayMode, OverlaySession};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{blocking, json_response, parse_json};

struct MountedMeta {
    capsule_id: [u8; 32],
    capsule_id_hex: String,
    target_sub_moe: String,
    mode: OverlayMode,
    bridge: &'static str,
    capsule_path: String,
    hints: Vec<String>,
}

#[derive(Default)]
struct OverlayRegistry {
    base_path: Option<PathBuf>,
    session: Option<OverlaySession>,
    mounted: Vec<MountedMeta>,
}

static REGISTRY: Mutex<OverlayRegistry> = Mutex::new(OverlayRegistry {
    base_path: None,
    session: None,
    mounted: Vec::new(),
});

fn lock() -> std::sync::MutexGuard<'static, OverlayRegistry> {
    REGISTRY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode_32(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(format!(
            "capsule_id must be a 64-character hex SHA-256 string (got {} chars)",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let pair = &trimmed[i * 2..i * 2 + 2];
        *slot = u8::from_str_radix(pair, 16)
            .map_err(|_| format!("invalid hex byte {pair:?} in capsule_id"))?;
    }
    Ok(out)
}

/// Current mounted overlays snapshot, shared by `GET /api/overlays`, `/api/status`,
/// and `mummu-app` IPC.
#[must_use]
pub fn snapshot_json() -> Value {
    let reg = lock();
    let base_model = reg
        .session
        .as_ref()
        .map(|s| s.base().manifest().model_name.clone());
    let base_path = reg.base_path.as_ref().map(|p| p.display().to_string());
    let overlays: Vec<Value> = reg
        .mounted
        .iter()
        .map(|m| {
            json!({
                "capsule_id": m.capsule_id_hex,
                "target_sub_moe": m.target_sub_moe,
                "mode": m.mode,
                "bridge": m.bridge,
                "capsule_path": m.capsule_path,
                "hints": m.hints,
            })
        })
        .collect();
    json!({
        "base_model": base_model,
        "base_path": base_path,
        "count": overlays.len(),
        "overlays": overlays,
    })
}

/// Reset the overlay registry between tests.
#[cfg(test)]
pub(crate) fn reset_for_tests() {
    let mut reg = lock();
    reg.base_path = None;
    reg.session = None;
    reg.mounted.clear();
}

/// `GET /api/overlays` — list active base `.mummu` model and mounted capsule overlays.
pub async fn list() -> Response {
    json_response(200, &snapshot_json())
}

#[derive(Deserialize)]
struct MountRequest {
    capsule_path: String,
    target_sub_moe: String,
    #[serde(default = "default_mode")]
    mode: OverlayMode,
    /// Optional base `.mummu` file path; initializes the [`OverlaySession`] when
    /// none is active yet (or switches base if no overlays are mounted).
    #[serde(default)]
    base_path: Option<String>,
    /// Whether to run full SHA-256 `verify_checksum()` on opened `.mummu` files (default: true).
    #[serde(default = "default_true")]
    verify_checksum: bool,
}

const fn default_mode() -> OverlayMode {
    OverlayMode::Add
}

const fn default_true() -> bool {
    true
}

/// `POST /api/overlays/mount` — validate and mount a `.mummu` capsule overlay.
pub async fn mount(body: Bytes) -> Response {
    let req: MountRequest = match parse_json(&body) {
        Ok(r) => r,
        Err(r) => return *r,
    };

    if req.capsule_path.trim().is_empty() {
        return json_response(400, &json!({"error": "capsule_path must not be empty"}));
    }
    if req.target_sub_moe.trim().is_empty() {
        return json_response(400, &json!({"error": "target_sub_moe must not be empty"}));
    }

    blocking(move || {
        let cap_path = PathBuf::from(&req.capsule_path);
        let capsule_file = match MummuFile::open(&cap_path) {
            Ok(f) => f,
            Err(e) => {
                return json_response(
                    400,
                    &json!({"error": format!("invalid capsule .mummu file: {e}")}),
                );
            }
        };
        if req.verify_checksum
            && let Err(e) = capsule_file.verify_checksum()
        {
            return json_response(
                400,
                &json!({"error": format!("capsule checksum verification failed: {e}")}),
            );
        }

        let Some(cap_manifest) = capsule_file.manifest().capsules.first().cloned() else {
            return json_response(
                400,
                &json!({"error": "overlay .mummu file contains no CapsuleManifest"}),
            );
        };

        let mut reg = lock();

        // Initialize or replace the OverlaySession if `base_path` was provided.
        if let Some(base_str) = req.base_path {
            let base_pb = PathBuf::from(&base_str);
            let need_open = reg.session.is_none() || reg.base_path.as_ref() != Some(&base_pb);
            if need_open {
                let base_file = match MummuFile::open(&base_pb) {
                    Ok(f) => f,
                    Err(e) => {
                        return json_response(
                            400,
                            &json!({"error": format!("invalid base .mummu file: {e}")}),
                        );
                    }
                };
                if req.verify_checksum
                    && let Err(e) = base_file.verify_checksum()
                {
                    return json_response(
                        400,
                        &json!({"error": format!("base .mummu checksum verification failed: {e}")}),
                    );
                }
                reg.session = Some(OverlaySession::new(base_file));
                reg.base_path = Some(base_pb);
                reg.mounted.clear();
            }
        }

        let Some(session) = reg.session.as_mut() else {
            return json_response(
                409,
                &json!({"error": "no base .mummu v2 model is active — provide \"base_path\" or load a .mummu base model first"}),
            );
        };

        if let Err(e) =
            session.mount_overlay(capsule_file, &req.target_sub_moe, req.mode, Bridge::Identity)
        {
            return json_response(
                400,
                &json!({"error": format!("capsule mount rejected: {e}")}),
            );
        }

        let id_hex = hex_encode(&cap_manifest.content_id);
        reg.mounted.push(MountedMeta {
            capsule_id: cap_manifest.content_id,
            capsule_id_hex: id_hex.clone(),
            target_sub_moe: req.target_sub_moe.clone(),
            mode: req.mode,
            bridge: "identity",
            capsule_path: req.capsule_path,
            hints: cap_manifest.hints,
        });

        let count = reg.mounted.len();
        json_response(
            200,
            &json!({
                "mounted": true,
                "capsule_id": id_hex,
                "target_sub_moe": req.target_sub_moe,
                "mode": req.mode,
                "bridge": "identity",
                "count": count,
            }),
        )
    })
    .await
}

#[derive(Deserialize)]
struct UnmountRequest {
    #[serde(default)]
    capsule_id: Option<String>,
    #[serde(default)]
    all: bool,
}

/// `POST /api/overlays/unmount` — unmount a capsule overlay by `capsule_id` (or `all: true`).
pub async fn unmount(body: Bytes) -> Response {
    let req: UnmountRequest = match parse_json(&body) {
        Ok(r) => r,
        Err(r) => return *r,
    };

    let mut reg = lock();
    if req.all {
        let removed = reg.mounted.len();
        let ids: Vec<[u8; 32]> = reg.mounted.iter().map(|m| m.capsule_id).collect();
        if let Some(session) = reg.session.as_mut() {
            for id in ids {
                session.unmount(&id);
            }
        }
        reg.mounted.clear();
        return json_response(
            200,
            &json!({"unmounted": true, "removed": removed, "count": 0}),
        );
    }

    let Some(id_hex) = req.capsule_id else {
        return json_response(
            400,
            &json!({"error": "provide \"capsule_id\" (64-char hex) or \"all\": true"}),
        );
    };

    let id_bytes = match hex_decode_32(&id_hex) {
        Ok(b) => b,
        Err(msg) => return json_response(400, &json!({"error": msg})),
    };

    let removed = reg
        .session
        .as_mut()
        .is_some_and(|session| session.unmount(&id_bytes));
    reg.mounted.retain(|m| m.capsule_id != id_bytes);

    if !removed {
        return json_response(
            404,
            &json!({"error": format!("overlay capsule '{id_hex}' is not mounted")}),
        );
    }

    let count = reg.mounted.len();
    json_response(
        200,
        &json!({
            "unmounted": true,
            "capsule_id": id_hex,
            "count": count,
        }),
    )
}
