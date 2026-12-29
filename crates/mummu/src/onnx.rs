//! ONNX import, front end — parse an `.onnx` graph, name what it needs,
//! refuse what Mummu cannot run. Roadmap P3: "**ONNX** (optional) —
//! `burn-import` ONNX→Burn for models distributed as ONNX graphs."
//!
//! `burn-import` is build-time code generation: a `build.rs` turns one known
//! `.onnx` file into a Burn module compiled into the binary. That is not a
//! runtime door for a model file a user points Mummu at, and it is not in
//! this workspace's lockfile (burn is pinned to `0.22.0-pre.3`; see the
//! workspace `Cargo.toml`). What a runtime door needs first — whichever way
//! execution eventually lands, codegen or an interpreter over Mummu's own
//! blocks — is to read the file: the graph's inputs and outputs with their
//! shapes, every node's op type, and the initializer tensors (the weights).
//! That is this module, with no new dependency: ONNX is protobuf, and the
//! wire format is a varint tag per field, so the reader below is a bounded
//! walk over the bytes, in the same spirit as [`crate::gguf`].
//!
//! What this module does **not** do: execute the graph, or generate Burn
//! code from it. [`OnnxModel::check_supported`] refuses a graph whose nodes
//! use op types outside [`SUPPORTED_OPS`] — by name, with counts — so an
//! unsupported model fails loudly at import instead of halfway through a
//! conversion. Initializers come out as named tensors with dims, dtype, and
//! payload ([`Initializer::f32_data`] decodes the common case), ready to
//! feed the same checked-load path the safetensors and GGUF importers use.
//! External-data initializers (weights in a sibling file, `data_location =
//! EXTERNAL`) are refused by name: silently reading them as empty tensors
//! would be a wrong model, not an import.
//!
//! Every parse is total and bounded — malformed or truncated input is a
//! loud [`OnnxError`], never a panic and never an unbounded allocation
//! (lengths are checked against the bytes actually present).

use std::collections::BTreeMap;
use std::path::Path;

/// Op types Mummu's blocks can express today, so a graph using only these
/// is a candidate for conversion. Anything else is refused by
/// [`OnnxModel::check_supported`] until a block exists for it. This list
/// is a statement about the block library, not a promise that a converter
/// for each op has been written.
pub const SUPPORTED_OPS: &[&str] = &[
    "Add", "Cast", "Concat", "Constant", "Div", "Erf", "Exp", "Gather", "Gelu", "Identity", "LayerNormalization", "MatMul", "Mul", "ReduceMean", "Relu", "Reshape", "Shape", "Sigmoid",
    "Slice", "Softmax", "Split", "Sqrt", "Sub", "Tanh", "Transpose", "Unsqueeze",
];

/// Why an ONNX file did not import.
#[derive(Debug, thiserror::Error)]
pub enum OnnxError {
    /// The bytes are not a well-formed protobuf message at the point named.
    #[error("onnx: malformed protobuf at byte {at}: {what}")]
    Malformed {
        /// Byte offset where the reader gave up.
        at: usize,
        /// What was wrong there.
        what: &'static str,
    },
    /// The model parsed, but its graph needs ops Mummu has no block for.
    /// Each entry is an op type and how many nodes use it.
    #[error("onnx: unsupported op types: {}", .0.iter().map(|(op, n)| format!("{op} ×{n}")).collect::<Vec<_>>().join(", "))]
    UnsupportedOps(Vec<(String, usize)>),
    /// An initializer's weights live in a sibling file (`data_location =
    /// EXTERNAL`); this reader does not follow them yet.
    #[error("onnx: initializer `{0}` uses external data, which is not read yet")]
    ExternalData(String),
    /// Reading the file itself failed.
    #[error("onnx: {0}")]
    Io(#[from] std::io::Error),
}

/// A graph input or output: name, element type (ONNX `TensorProto.DataType`
/// numbering; 1 = float, 10 = float16, 16 = bfloat16), and shape, where a
/// `None` dim is symbolic (`dim_param`, e.g. `"batch"`) or unknown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueInfo {
    /// The value's name in the graph.
    pub name: String,
    /// ONNX element type code, `None` if the file does not declare one.
    pub elem_type: Option<i32>,
    /// Declared shape; `None` dims are symbolic or unknown.
    pub shape: Vec<Option<i64>>,
}

/// One node of the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    /// Op type, e.g. `"MatMul"`.
    pub op_type: String,
    /// Op domain; empty is the default ONNX domain.
    pub domain: String,
    /// Node name, if the file gives one.
    pub name: String,
    /// Input value names (empty string = omitted optional input).
    pub inputs: Vec<String>,
    /// Output value names.
    pub outputs: Vec<String>,
}

/// A weight tensor embedded in the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Initializer {
    /// Tensor name, as nodes refer to it.
    pub name: String,
    /// Dimensions.
    pub dims: Vec<i64>,
    /// ONNX `TensorProto.DataType` code (1 = float, 7 = int64, …).
    pub data_type: i32,
    /// The payload: `raw_data` verbatim when present, else the packed
    /// repeated field re-encoded little-endian for float/int32/int64/double.
    pub data: Vec<u8>,
}

impl Initializer {
    /// Element count the dims declare (1 for a scalar).
    #[must_use]
    pub fn elements(&self) -> i64 {
        self.dims.iter().product::<i64>().max(0)
    }

    /// Decode a float (data_type 1) initializer. `None` for any other
    /// dtype, or if the payload is not exactly `elements × 4` bytes —
    /// a short payload is a corrupt file, not a tensor to zero-pad.
    #[must_use]
    pub fn f32_data(&self) -> Option<Vec<f32>> {
        if self.data_type != 1 || i64::try_from(self.data.len()).ok()? != self.elements().checked_mul(4)? {
            return None;
        }
        Some(self.data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

/// A parsed `.onnx` model: enough of `ModelProto`/`GraphProto` to decide
/// whether Mummu can take the model and to hand its weights to a loader.
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxModel {
    /// `producer_name`, if declared.
    pub producer: String,
    /// Opset imports as `(domain, version)`; empty domain is ONNX proper.
    pub opsets: Vec<(String, i64)>,
    /// Graph name, if declared.
    pub graph_name: String,
    /// Declared graph inputs (initializers may also appear here in older
    /// files; they are kept as declared).
    pub inputs: Vec<ValueInfo>,
    /// Declared graph outputs.
    pub outputs: Vec<ValueInfo>,
    /// Nodes in file order (ONNX requires topological order).
    pub nodes: Vec<Node>,
    /// Embedded weight tensors.
    pub initializers: Vec<Initializer>,
}

impl OnnxModel {
    /// Parse a model from bytes.
    ///
    /// # Errors
    /// [`OnnxError::Malformed`] on bytes that are not a well-formed
    /// `ModelProto`, [`OnnxError::ExternalData`] if an initializer's
    /// weights live in a sibling file.
    pub fn parse(bytes: &[u8]) -> Result<Self, OnnxError> {
        let mut model = Self { producer: String::new(), opsets: Vec::new(), graph_name: String::new(), inputs: Vec::new(), outputs: Vec::new(), nodes: Vec::new(), initializers: Vec::new() };
        let mut graph: Option<&[u8]> = None;
        fields(bytes, |num, wire, at| {
            match (num, wire) {
                (1, Wire::Bytes(b)) => model.producer = text(b, at)?,       // producer_name
                (7, Wire::Bytes(b)) => graph = Some(b),                     // graph
                (8, Wire::Bytes(b)) => model.opsets.push(opset(b)?),        // opset_import
                _ => {}
            }
            Ok(())
        })?;
        let graph = graph.ok_or(OnnxError::Malformed { at: 0, what: "ModelProto has no graph (field 7)" })?;
        fields(graph, |num, wire, at| {
            match (num, wire) {
                (1, Wire::Bytes(b)) => model.nodes.push(node(b)?),          // node
                (2, Wire::Bytes(b)) => model.graph_name = text(b, at)?,     // name
                (5, Wire::Bytes(b)) => model.initializers.push(initializer(b)?), // initializer
                (11, Wire::Bytes(b)) => model.inputs.push(value_info(b)?),  // input
                (12, Wire::Bytes(b)) => model.outputs.push(value_info(b)?), // output
                _ => {}
            }
            Ok(())
        })?;
        Ok(model)
    }

    /// Read and parse a model file.
    ///
    /// # Errors
    /// [`OnnxError::Io`] if the file cannot be read; otherwise as
    /// [`OnnxModel::parse`].
    pub fn from_path(path: &Path) -> Result<Self, OnnxError> {
        Self::parse(&std::fs::read(path)?)
    }

    /// Op types the graph uses that are not in [`SUPPORTED_OPS`], with
    /// node counts, sorted by name. A non-default domain counts as its
    /// own op (`domain:Op`), since Mummu has no custom-op blocks.
    #[must_use]
    pub fn unsupported_ops(&self) -> Vec<(String, usize)> {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for node in &self.nodes {
            if node.domain.is_empty() && SUPPORTED_OPS.contains(&node.op_type.as_str()) {
                continue;
            }
            let key = if node.domain.is_empty() { node.op_type.clone() } else { format!("{}:{}", node.domain, node.op_type) };
            *counts.entry(key).or_insert(0) += 1;
        }
        counts.into_iter().collect()
    }

    /// Refuse the model, naming every unsupported op type, unless the
    /// whole graph is within [`SUPPORTED_OPS`].
    ///
    /// # Errors
    /// [`OnnxError::UnsupportedOps`] listing each unsupported op type
    /// and how many nodes use it.
    pub fn check_supported(&self) -> Result<(), OnnxError> {
        let unsupported = self.unsupported_ops();
        if unsupported.is_empty() { Ok(()) } else { Err(OnnxError::UnsupportedOps(unsupported)) }
    }

    /// The initializer with this name, if the file embeds one.
    #[must_use]
    pub fn initializer(&self, name: &str) -> Option<&Initializer> {
        self.initializers.iter().find(|t| t.name == name)
    }
}

fn opset(bytes: &[u8]) -> Result<(String, i64), OnnxError> {
    let (mut domain, mut version) = (String::new(), 0_i64);
    fields(bytes, |num, wire, at| {
        match (num, wire) {
            (1, Wire::Bytes(b)) => domain = text(b, at)?,
            (2, Wire::Varint(v)) => version = i64::try_from(v).unwrap_or(i64::MAX),
            _ => {}
        }
        Ok(())
    })?;
    Ok((domain, version))
}

fn node(bytes: &[u8]) -> Result<Node, OnnxError> {
    let mut node = Node { op_type: String::new(), domain: String::new(), name: String::new(), inputs: Vec::new(), outputs: Vec::new() };
    fields(bytes, |num, wire, at| {
        match (num, wire) {
            (1, Wire::Bytes(b)) => node.inputs.push(text(b, at)?),
            (2, Wire::Bytes(b)) => node.outputs.push(text(b, at)?),
            (3, Wire::Bytes(b)) => node.name = text(b, at)?,
            (4, Wire::Bytes(b)) => node.op_type = text(b, at)?,
            (7, Wire::Bytes(b)) => node.domain = text(b, at)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(node)
}

fn initializer(bytes: &[u8]) -> Result<Initializer, OnnxError> {
    let mut tensor = Initializer { name: String::new(), dims: Vec::new(), data_type: 0, data: Vec::new() };
    let mut external = false;
    fields(bytes, |num, wire, at| {
        match (num, wire) {
            // dims: packed varints (proto3) or one varint per field (proto2).
            (1, Wire::Bytes(b)) => packed_varints(b, at, &mut tensor.dims)?,
            (1, Wire::Varint(v)) => tensor.dims.push(i64::try_from(v).unwrap_or(i64::MAX)),
            (2, Wire::Varint(v)) => tensor.data_type = i32::try_from(v).unwrap_or(0),
            // float_data / int32_data / int64_data / double_data, packed:
            // keep the payload bytes; f32_data decodes the float case.
            (4 | 5 | 7 | 10, Wire::Bytes(b)) if tensor.data.is_empty() => tensor.data = b.to_vec(),
            (8, Wire::Bytes(b)) => tensor.name = text(b, at)?,
            (9, Wire::Bytes(b)) => tensor.data = b.to_vec(), // raw_data wins
            (14, Wire::Varint(1)) => external = true,        // data_location = EXTERNAL
            _ => {}
        }
        Ok(())
    })?;
    if external {
        return Err(OnnxError::ExternalData(tensor.name));
    }
    Ok(tensor)
}

fn value_info(bytes: &[u8]) -> Result<ValueInfo, OnnxError> {
    let mut info = ValueInfo { name: String::new(), elem_type: None, shape: Vec::new() };
    fields(bytes, |num, wire, at| {
        match (num, wire) {
            (1, Wire::Bytes(b)) => info.name = text(b, at)?,
            (2, Wire::Bytes(b)) => {
                // TypeProto: field 1 is tensor_type { elem_type = 1, shape = 2 }.
                fields(b, |num, wire, _| {
                    if let (1, Wire::Bytes(tensor)) = (num, wire) {
                        fields(tensor, |num, wire, _| {
                            match (num, wire) {
                                (1, Wire::Varint(v)) => info.elem_type = i32::try_from(v).ok(),
                                (2, Wire::Bytes(shape)) => {
                                    // TensorShapeProto: repeated dim = 1,
                                    // each { dim_value = 1 | dim_param = 2 }.
                                    fields(shape, |num, wire, _| {
                                        if let (1, Wire::Bytes(dim)) = (num, wire) {
                                            let mut value = None;
                                            fields(dim, |num, wire, _| {
                                                if let (1, Wire::Varint(v)) = (num, wire) {
                                                    value = i64::try_from(v).ok();
                                                }
                                                Ok(())
                                            })?;
                                            info.shape.push(value);
                                        }
                                        Ok(())
                                    })?;
                                }
                                _ => {}
                            }
                            Ok(())
                        })?;
                    }
                    Ok(())
                })?;
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(info)
}

fn text(bytes: &[u8], at: usize) -> Result<String, OnnxError> {
    String::from_utf8(bytes.to_vec()).map_err(|_| OnnxError::Malformed { at, what: "string field is not UTF-8" })
}

fn packed_varints(bytes: &[u8], at: usize, out: &mut Vec<i64>) -> Result<(), OnnxError> {
    let mut rest = bytes;
    while !rest.is_empty() {
        let (value, used) = varint(rest, at)?;
        out.push(i64::try_from(value).unwrap_or(i64::MAX));
        rest = &rest[used..];
    }
    Ok(())
}

/// One protobuf field's payload, by wire type. Fixed32/64 payloads are
/// handed over as bytes too; this reader only needs to skip or keep them.
enum Wire<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

/// Walk one protobuf message, calling `visit(field_number, payload, offset)`
/// per field. Unknown fields are the visitor's to ignore; malformed bytes
/// (truncated varint, length past the end, group wire types, field 0) are
/// a loud error, never a panic.
fn fields(bytes: &[u8], mut visit: impl FnMut(u32, Wire<'_>, usize) -> Result<(), OnnxError>) -> Result<(), OnnxError> {
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        let (tag, used) = varint(&bytes[at..], at)?;
        at += used;
        let (number, kind) = (u32::try_from(tag >> 3).unwrap_or(0), tag & 7);
        if number == 0 {
            return Err(OnnxError::Malformed { at: start, what: "field number 0" });
        }
        let wire = match kind {
            0 => {
                let (value, used) = varint(&bytes[at..], at)?;
                at += used;
                Wire::Varint(value)
            }
            1 | 5 => {
                let width = if kind == 1 { 8 } else { 4 };
                let end = at.checked_add(width).filter(|&end| end <= bytes.len()).ok_or(OnnxError::Malformed { at: start, what: "fixed-width field runs past the end" })?;
                let payload = &bytes[at..end];
                at = end;
                Wire::Bytes(payload)
            }
            2 => {
                let (len, used) = varint(&bytes[at..], at)?;
                at += used;
                let len = usize::try_from(len).map_err(|_| OnnxError::Malformed { at: start, what: "length does not fit" })?;
                let end = at.checked_add(len).filter(|&end| end <= bytes.len()).ok_or(OnnxError::Malformed { at: start, what: "length-delimited field runs past the end" })?;
                let payload = &bytes[at..end];
                at = end;
                Wire::Bytes(payload)
            }
            _ => return Err(OnnxError::Malformed { at: start, what: "group or reserved wire type" }),
        };
        visit(number, wire, start)?;
    }
    Ok(())
}

/// One base-128 varint: value and bytes consumed. At most 10 bytes (a u64);
/// longer, or running off the end, is malformed.
fn varint(bytes: &[u8], at: usize) -> Result<(u64, usize), OnnxError> {
    let mut value: u64 = 0;
    for (i, &byte) in bytes.iter().take(10).enumerate() {
        value |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            return Ok((value, i + 1));
        }
    }
    Err(OnnxError::Malformed { at, what: "varint is truncated or longer than a u64" })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal protobuf encoder for fixtures: tag, varint, length-delimited.
    fn tag(field: u32, kind: u64) -> Vec<u8> {
        varint_bytes((u64::from(field) << 3) | kind)
    }
    fn varint_bytes(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = u8::try_from(value & 0x7f).unwrap();
            value >>= 7;
            out.push(if value == 0 { byte } else { byte | 0x80 });
            if value == 0 {
                return out;
            }
        }
    }
    fn bytes_field(field: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = tag(field, 2);
        out.extend(varint_bytes(u64::try_from(payload.len()).unwrap()));
        out.extend_from_slice(payload);
        out
    }
    fn varint_field(field: u32, value: u64) -> Vec<u8> {
        let mut out = tag(field, 0);
        out.extend(varint_bytes(value));
        out
    }
    fn text_field(field: u32, text: &str) -> Vec<u8> {
        bytes_field(field, text.as_bytes())
    }

    fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for input in inputs {
            out.extend(text_field(1, input));
        }
        for output in outputs {
            out.extend(text_field(2, output));
        }
        out.extend(text_field(4, op));
        out
    }

    fn value_info(name: &str, elem: u64, dims: &[Option<u64>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for dim in dims {
            let body = match dim {
                Some(value) => varint_field(1, *value),
                None => text_field(2, "batch"),
            };
            shape.extend(bytes_field(1, &body));
        }
        let mut tensor = varint_field(1, elem);
        tensor.extend(bytes_field(2, &shape));
        let mut out = text_field(1, name);
        out.extend(bytes_field(2, &bytes_field(1, &tensor)));
        out
    }

    fn model(graph: &[u8]) -> Vec<u8> {
        let mut opset = varint_field(2, 17);
        opset.splice(0..0, text_field(1, ""));
        let mut out = text_field(1, "fixture");
        out.extend(bytes_field(7, graph));
        out.extend(bytes_field(8, &opset));
        out
    }

    #[test]
    fn parses_graph_weights_and_shapes() {
        // W: 2x2 float initializer in raw_data; y = MatMul(x, W) then Relu.
        let raw: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut packed_dims = varint_bytes(2);
        packed_dims.extend(varint_bytes(2));
        let mut w = bytes_field(1, &packed_dims);
        w.extend(varint_field(2, 1));
        w.extend(text_field(8, "W"));
        w.extend(bytes_field(9, &raw));

        let mut graph = bytes_field(1, &node("MatMul", &["x", "W"], &["h"]));
        graph.extend(bytes_field(1, &node("Relu", &["h"], &["y"])));
        graph.extend(text_field(2, "g"));
        graph.extend(bytes_field(5, &w));
        graph.extend(bytes_field(11, &value_info("x", 1, &[None, Some(2)])));
        graph.extend(bytes_field(12, &value_info("y", 1, &[None, Some(2)])));

        let parsed = OnnxModel::parse(&model(&graph)).unwrap();
        assert_eq!(parsed.producer, "fixture");
        assert_eq!(parsed.opsets, vec![(String::new(), 17)]);
        assert_eq!(parsed.graph_name, "g");
        assert_eq!(parsed.nodes.len(), 2);
        assert_eq!(parsed.nodes[0].op_type, "MatMul");
        assert_eq!(parsed.inputs[0].shape, vec![None, Some(2)]);
        assert_eq!(parsed.inputs[0].elem_type, Some(1));
        let w = parsed.initializer("W").unwrap();
        assert_eq!(w.dims, vec![2, 2]);
        assert_eq!(w.f32_data(), Some(vec![1.0, 2.0, 3.0, 4.0]));
        parsed.check_supported().unwrap();
    }

    #[test]
    fn unsupported_ops_are_refused_by_name_with_counts() {
        let mut graph = bytes_field(1, &node("Conv", &["x"], &["h"]));
        graph.extend(bytes_field(1, &node("Conv", &["h"], &["h2"])));
        graph.extend(bytes_field(1, &node("Relu", &["h2"], &["y"])));
        let parsed = OnnxModel::parse(&model(&graph)).unwrap();
        assert_eq!(parsed.unsupported_ops(), vec![("Conv".to_string(), 2)]);
        assert!(matches!(parsed.check_supported(), Err(OnnxError::UnsupportedOps(_))));
    }

    #[test]
    fn external_data_is_refused_by_name() {
        let mut w = varint_field(2, 1);
        w.extend(text_field(8, "big"));
        w.extend(varint_field(14, 1));
        let graph = bytes_field(5, &w);
        assert!(matches!(OnnxModel::parse(&model(&graph)), Err(OnnxError::ExternalData(name)) if name == "big"));
    }

    #[test]
    fn malformed_bytes_are_errors_not_panics() {
        assert!(OnnxModel::parse(&[]).is_err()); // no graph
        assert!(OnnxModel::parse(&[0x3a, 0x05, 0x01]).is_err()); // length past end
        assert!(OnnxModel::parse(&[0x00]).is_err()); // field 0
        assert!(OnnxModel::parse(&[0x80]).is_err()); // truncated varint
    }
}
