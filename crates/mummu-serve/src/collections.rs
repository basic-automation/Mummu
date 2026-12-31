//! Persistent server-side RAG collections (`/api/rag/collections`), backed by
//! [`mummu::rag::Index`].
//!
//! Collections are stored atomically as `<models_root>/rag_collections/<name>.mrag`
//! using `mummu::rag::Index::save` / `mummu::rag::Index::load`, alongside the
//! existing stateless `POST /api/rag` endpoint in [`crate::retrieval`].

use std::path::PathBuf;

use axum::body::Bytes;
use axum::extract::Path;
use axum::response::Response;
use mummu::rag::{Entry, Index, Passage, grounding_system_prompt};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{blocking, json_response, models_root, parse_json};

const COLLECTIONS_DIR: &str = "rag_collections";
const EXT: &str = "mrag";
const DEFAULT_TOP_K: usize = 5;
const MAX_TOP_K: usize = 100;

fn collections_dir() -> PathBuf {
    models_root().join(COLLECTIONS_DIR)
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 64 {
        return Err("collection name must be 1..=64 characters".to_owned());
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(
            "collection name may only contain ASCII letters, digits, '-' and '_'".to_owned(),
        );
    }
    Ok(())
}

fn collection_path(name: &str) -> PathBuf {
    collections_dir().join(format!("{name}.{EXT}"))
}

#[derive(Deserialize)]
struct EntryInput {
    doc: String,
    #[serde(default)]
    chunk: usize,
    text: String,
    vector: Vec<f32>,
    #[serde(default)]
    meta: Value,
}

#[derive(Deserialize)]
struct CreateCollectionRequest {
    name: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    dims: Option<usize>,
    #[serde(default)]
    entries: Vec<EntryInput>,
}

/// `POST /api/rag/collections` — create a new persistent collection or append
/// entries to an existing one.
pub async fn create_or_upsert(body: Bytes) -> Response {
    let req: CreateCollectionRequest = match parse_json(&body) {
        Ok(r) => r,
        Err(r) => return *r,
    };
    if let Err(msg) = validate_name(&req.name) {
        return json_response(400, &json!({"error": msg}));
    }

    let path = collection_path(&req.name);
    let dir = collections_dir();

    blocking(move || {
        if let Err(e) = std::fs::create_dir_all(&dir) {
            return json_response(
                500,
                &json!({"error": format!("failed to create collections dir: {e}")}),
            );
        }

        let existed = path.exists();
        let mut index = if existed {
            match Index::load(&path) {
                Ok(idx) => idx,
                Err(e) => {
                    return json_response(
                        500,
                        &json!({"error": format!("failed to load collection '{}': {e}", req.name)}),
                    );
                }
            }
        } else {
            let inferred_dims = req
                .dims
                .or_else(|| req.entries.first().map(|e| e.vector.len()));
            let Some(dims) = inferred_dims.filter(|&d| d > 0) else {
                return json_response(
                    400,
                    &json!({"error": "new collection requires positive \"dims\" or at least one entry with a non-empty \"vector\""}),
                );
            };
            let model = req.model.unwrap_or_else(|| "custom".to_owned());
            Index::new(model, dims)
        };

        let mut added = 0usize;
        for item in req.entries {
            let entry = Entry {
                doc: item.doc,
                chunk: item.chunk,
                text: item.text,
                meta: item.meta,
            };
            if let Err(e) = index.add(&item.vector, entry) {
                return json_response(400, &json!({"error": format!("invalid entry: {e}")}));
            }
            added += 1;
        }

        if let Err(e) = index.save(&path) {
            return json_response(
                500,
                &json!({"error": format!("failed to save collection '{}': {e}", req.name)}),
            );
        }

        let status = if existed { 200 } else { 201 };
        json_response(
            status,
            &json!({
                "name": req.name,
                "model": index.model,
                "dims": index.dims(),
                "entries": index.len(),
                "documents": index.documents().len(),
                "added": added,
            }),
        )
    })
    .await
}

/// `GET /api/rag/collections` — list all persisted RAG collections.
pub async fn list() -> Response {
    let dir = collections_dir();
    blocking(move || {
        let mut collections = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(std::fs::DirEntry::file_name);
            for entry in entries {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some(EXT) {
                    continue;
                }
                let Some(name) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if let Ok(idx) = Index::load(&path) {
                    collections.push(json!({
                        "name": name,
                        "model": idx.model,
                        "dims": idx.dims(),
                        "entries": idx.len(),
                        "documents": idx.documents().len(),
                    }));
                }
            }
        }
        json_response(200, &json!({"collections": collections}))
    })
    .await
}

#[derive(Deserialize)]
struct QueryCollectionRequest {
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

/// `POST /api/rag/collections/{name}/query` — query a persisted RAG collection
/// by embedding vector, returning ranked hits and a grounded system prompt.
pub async fn query(Path(name): Path<String>, body: Bytes) -> Response {
    if let Err(msg) = validate_name(&name) {
        return json_response(400, &json!({"error": msg}));
    }
    let req: QueryCollectionRequest = match parse_json(&body) {
        Ok(r) => r,
        Err(r) => return *r,
    };

    let Some(vector) = req.vector else {
        let hint = req.query.as_deref().map_or("", |_| " (text-only query requires a loaded embedder or a precomputed \"vector\")");
        return json_response(
            400,
            &json!({"error": format!("collection query requires a \"vector\" field{hint}")}),
        );
    };

    let top_k = req.top_k.unwrap_or(DEFAULT_TOP_K).clamp(1, MAX_TOP_K);
    let path = collection_path(&name);

    blocking(move || {
        if !path.exists() {
            return json_response(
                404,
                &json!({"error": format!("collection '{name}' not found")}),
            );
        }
        let index = match Index::load(&path) {
            Ok(idx) => idx,
            Err(e) => {
                return json_response(
                    500,
                    &json!({"error": format!("failed to load collection '{name}': {e}")}),
                );
            }
        };
        let hits = match index.search(&vector, top_k) {
            Ok(h) => h,
            Err(e) => {
                return json_response(400, &json!({"error": format!("search failed: {e}")}));
            }
        };

        let mut hit_json = Vec::with_capacity(hits.len());
        let mut passages = Vec::with_capacity(hits.len());
        for hit in &hits {
            if let Some(entry) = index.entry(hit.slot) {
                hit_json.push(json!({
                    "slot": hit.slot,
                    "score": hit.score,
                    "doc": entry.doc,
                    "chunk": entry.chunk,
                    "text": entry.text,
                    "meta": entry.meta,
                }));
                passages.push(Passage {
                    source: entry.doc.as_str(),
                    text: entry.text.as_str(),
                });
            }
        }
        let system = grounding_system_prompt(&passages);

        json_response(
            200,
            &json!({
                "collection": name,
                "model": index.model,
                "hits": hit_json,
                "system": system,
            }),
        )
    })
    .await
}

/// `DELETE /api/rag/collections/{name}` — delete a persisted RAG collection.
pub async fn delete(Path(name): Path<String>) -> Response {
    if let Err(msg) = validate_name(&name) {
        return json_response(400, &json!({"error": msg}));
    }
    let path = collection_path(&name);
    blocking(move || {
        if !path.exists() {
            return json_response(
                404,
                &json!({"error": format!("collection '{name}' not found")}),
            );
        }
        match std::fs::remove_file(&path) {
            Ok(()) => json_response(200, &json!({"deleted": true, "name": name})),
            Err(e) => json_response(
                500,
                &json!({"error": format!("failed to delete collection '{name}': {e}")}),
            ),
        }
    })
    .await
}
