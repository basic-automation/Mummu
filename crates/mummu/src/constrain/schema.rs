//! JSON Schema as a decoding constraint: the schema-shaped half of
//! [`super`], where [`super::Json`] is the syntax-shaped half.
//!
//! **How it decides.** A candidate token is allowed iff the text so far
//! plus the token is still a *prefix of some document the schema accepts*.
//! That is checked directly rather than with a compiled automaton: the
//! accepted text is re-parsed into a partial value (a tree whose leaves may
//! be half-written — a string without its closing quote, a number without
//! its terminator, an object still expecting keys), and the partial value
//! is checked against the schema under "could this still be completed?"
//! rules. A half-written string is feasible when some completion satisfies
//! the length bounds (and, for `enum`, when it is a prefix of a listed
//! string); a half-written object is feasible when its keys so far are
//! allowed, unduplicated, and every required key can still be added.
//!
//! The re-parse is O(document) per candidate test. That sounds expensive
//! and mostly is not: the decode loop only walks candidates when the
//! model's preferred token was rejected (see the module comment in
//! [`super`]), and structured answers are short. What it buys is that the
//! schema semantics live in one readable feasibility function instead of a
//! pushdown machine with a state per keyword combination.
//!
//! **What is refused, by name.** Compiling a schema fails — naming the
//! keyword — for anything this module does not enforce: `pattern`,
//! `format`, numeric bounds (`minimum`, `multipleOf`, …), `not`,
//! `if`/`then`/`else`, `contains`, `patternProperties`, `propertyNames`,
//! dependencies, `uniqueItems: true`, and `$ref`s that do not point into
//! the document's own `$defs`. Silently ignoring a keyword would hand the
//! client a document that parses and then fails its own validation, which
//! is the failure this whole module exists to prevent. Annotation keywords
//! (`title`, `description`, `default`, …) are accepted and ignored, as the
//! specification intends.
//!
//! **Known looseness.** Feasibility is a prefix test, so a few schemas can
//! still paint the model into a corner the prefix test cannot see: a
//! `oneOf` whose branches both match the finished value is only caught when
//! the value closes (the closing token is then refused, and if no other
//! token can rescue the document the decode stalls against the token cap
//! rather than emitting an invalid document), and a numeric `enum` is
//! checked exactly only once the number terminates. In both cases the
//! guarantee that matters — *emitted output satisfies the schema* — holds;
//! what can fail is finding a completion at all.
//!
//! Integers must be written in plain form (`12`, not `1.2e1` or `12.0`):
//! the schema accepts those spellings, but forcing the plain one keeps the
//! prefix test exact, and every integer has a plain spelling.

use std::sync::Arc;

use serde_json::{Map, Value};

use super::{Constraint, Json, TokenBytes};

/// A compiled JSON Schema, ready to constrain a decode. Cheap to clone
/// behind the `Arc` the server holds; compile once per request.
#[derive(Debug)]
pub struct Schema {
    root: Node,
    /// `$defs` entries, indexed by the `Ref` nodes that point at them.
    defs: Vec<Node>,
}

#[derive(Debug)]
enum Node {
    /// `{}` / `true`: anything goes.
    Any,
    /// `false`: nothing goes.
    Never,
    Enum(Vec<Value>),
    Str {
        min: Option<usize>,
        max: Option<usize>,
        /// True when `type` named this kind: a value of another kind is
        /// infeasible. False for a typeless schema's keyword family, which
        /// binds only values of its own kind.
        binds: bool,
    },
    Num {
        integer: bool,
        binds: bool,
    },
    Bool,
    Null,
    Object {
        props: Vec<(String, Node)>,
        required: Vec<String>,
        additional: Additional,
        min: Option<usize>,
        max: Option<usize>,
        binds: bool,
    },
    Array {
        prefix: Vec<Node>,
        /// Schema for elements past `prefix`; `None` forbids them
        /// (`items: false`), `Some(Any)` is the unconstrained default.
        items: Option<Box<Node>>,
        min: Option<usize>,
        max: Option<usize>,
        binds: bool,
    },
    AnyOf(Vec<Node>),
    OneOf(Vec<Node>),
    AllOf(Vec<Node>),
    Ref(usize),
}

#[derive(Debug)]
enum Additional {
    Allow,
    Deny,
    Schema(Box<Node>),
}

/// Keywords that carry no constraint and may be ignored safely.
const ANNOTATIONS: &[&str] = &[
    "$schema",
    "$id",
    "$comment",
    "$vocabulary",
    "title",
    "description",
    "default",
    "examples",
    "example",
    "deprecated",
    "readOnly",
    "writeOnly",
];

/// Maximum nesting depth for JSON Schema compilation, feasibility checks,
/// and partial JSON parsing, preventing stack overflow on deeply nested or
/// cyclic schemas.
const MAX_DEPTH: usize = 64;

struct Compiler {
    /// Raw `$defs` values, compiled lazily so recursive schemas work: a
    /// `$ref` reserves its slot before the target is compiled.
    raw_defs: Vec<(String, Value)>,
    defs: Vec<Option<Node>>,
}

impl Schema {
    /// Compile a JSON Schema document. The error names the unsupported
    /// keyword or malformed construct, so the server can hand it to the
    /// client verbatim.
    pub fn compile(doc: &Value) -> Result<Arc<Self>, String> {
        let mut raw_defs = Vec::new();
        if let Some(obj) = doc.as_object() {
            for key in ["$defs", "definitions"] {
                if let Some(defs) = obj.get(key) {
                    let defs = defs
                        .as_object()
                        .ok_or_else(|| format!("`{key}` must be an object of schemas"))?;
                    for (name, sub) in defs {
                        raw_defs.push((name.clone(), sub.clone()));
                    }
                }
            }
        }
        let mut cx = Compiler {
            defs: (0..raw_defs.len()).map(|_| None).collect(),
            raw_defs,
        };
        let root = cx.node(doc, 0)?;
        // Compile every definition the root reached (slots left `None` are
        // unreferenced; give them `Any` so indices stay stable).
        let defs = cx
            .defs
            .into_iter()
            .map(|d| d.unwrap_or(Node::Any))
            .collect::<Vec<_>>();
        let schema = Self { root, defs };
        // The syntax automaton only opens a document with a container (see
        // `Json`), so a schema that admits only scalars could never emit
        // anything. Refuse it here, where the reason can be named, rather
        // than stalling a decode.
        if !schema.can_be_container(&schema.root, 0) {
            return Err(
                "the top-level schema must allow an object or an array — this server \
                 constrains a whole JSON document, and a bare scalar has no decidable end"
                    .into(),
            );
        }
        Ok(Arc::new(schema))
    }

    fn can_be_container(&self, node: &Node, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return false;
        }
        match node {
            Node::Any | Node::Object { .. } | Node::Array { .. } => true,
            Node::Enum(values) => values.iter().any(|v| v.is_object() || v.is_array()),
            Node::AnyOf(ns) | Node::OneOf(ns) => {
                ns.iter().any(|n| self.can_be_container(n, depth + 1))
            }
            Node::AllOf(ns) => ns.iter().all(|n| self.can_be_container(n, depth + 1)),
            Node::Ref(i) => self
                .defs
                .get(*i)
                .is_some_and(|n| self.can_be_container(n, depth + 1)),
            Node::Never | Node::Str { .. } | Node::Num { .. } | Node::Bool | Node::Null => false,
        }
    }
}

impl Compiler {
    fn node(&mut self, doc: &Value, depth: usize) -> Result<Node, String> {
        if depth > MAX_DEPTH {
            return Err(format!("JSON Schema nesting exceeds maximum depth of {MAX_DEPTH}"));
        }
        match doc {
            Value::Bool(true) => Ok(Node::Any),
            Value::Bool(false) => Ok(Node::Never),
            Value::Object(obj) => self.object_node(obj, depth),
            _ => Err("a schema must be an object or a boolean".into()),
        }
    }

    fn object_node(&mut self, obj: &Map<String, Value>, depth: usize) -> Result<Node, String> {
        // Combinators and `$ref` may sit beside ordinary keywords; the
        // whole object is the conjunction of its parts.
        let mut parts: Vec<Node> = Vec::new();
        let mut rest = obj.clone();
        for key in ["$defs", "definitions"] {
            rest.remove(key);
        }
        if let Some(r) = rest.remove("$ref") {
            parts.push(self.reference(&r, depth)?);
        }
        for (key, make) in [
            ("anyOf", Node::AnyOf as fn(Vec<Node>) -> Node),
            ("oneOf", Node::OneOf),
            ("allOf", Node::AllOf),
        ] {
            if let Some(list) = rest.remove(key) {
                let list = list
                    .as_array()
                    .filter(|l| !l.is_empty())
                    .ok_or_else(|| format!("`{key}` must be a non-empty array of schemas"))?;
                let nodes = list
                    .iter()
                    .map(|s| self.node(s, depth + 1))
                    .collect::<Result<Vec<_>, _>>()?;
                parts.push(make(nodes));
            }
        }
        if !rest.is_empty() {
            parts.push(self.typed_node(&rest, depth)?);
        }
        Ok(match parts.len() {
            0 => Node::Any,
            1 => parts.pop().expect("one part"),
            _ => Node::AllOf(parts),
        })
    }

    fn reference(&mut self, r: &Value, depth: usize) -> Result<Node, String> {
        let r = r
            .as_str()
            .ok_or_else(|| "`$ref` must be a string".to_string())?;
        let name = r
            .strip_prefix("#/$defs/")
            .or_else(|| r.strip_prefix("#/definitions/"))
            .ok_or_else(|| {
                format!("unsupported `$ref` {r:?} — only references into the document's own `$defs` are supported")
            })?;
        // JSON Pointer unescaping for the two escapes it defines.
        let name = name.replace("~1", "/").replace("~0", "~");
        let idx = self
            .raw_defs
            .iter()
            .position(|(n, _)| *n == name)
            .ok_or_else(|| format!("`$ref` {r:?} names no entry in `$defs`"))?;
        if self.defs[idx].is_none() {
            // Reserve before compiling so a recursive schema terminates.
            self.defs[idx] = Some(Node::Any);
            let raw = self.raw_defs[idx].1.clone();
            self.defs[idx] = Some(self.node(&raw, depth + 1)?);
        }
        Ok(Node::Ref(idx))
    }

    /// A schema object with no combinators left: `enum`/`const`, or a
    /// `type` with its type-specific keywords.
    fn typed_node(&mut self, obj: &Map<String, Value>, depth: usize) -> Result<Node, String> {
        for key in obj.keys() {
            match key.as_str() {
                k if ANNOTATIONS.contains(&k) => {}
                "type" | "enum" | "const" | "properties" | "required" | "additionalProperties"
                | "minProperties" | "maxProperties" | "items" | "prefixItems" | "minItems"
                | "maxItems" | "minLength" | "maxLength" => {}
                other => {
                    return Err(format!(
                        "unsupported JSON Schema keyword `{other}` — this server enforces \
                         types, properties/required/additionalProperties, items/prefixItems, \
                         length and count bounds, enum/const, anyOf/oneOf/allOf and $defs/$ref"
                    ));
                }
            }
        }
        if let Some(values) = obj.get("enum") {
            let values = values
                .as_array()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| "`enum` must be a non-empty array".to_string())?;
            return Ok(Node::Enum(values.clone()));
        }
        if let Some(value) = obj.get("const") {
            return Ok(Node::Enum(vec![value.clone()]));
        }
        let types: Vec<&str> = match obj.get("type") {
            None => Vec::new(),
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(ts)) => ts
                .iter()
                .map(|t| {
                    t.as_str()
                        .ok_or_else(|| "`type` entries must be strings".to_string())
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err("`type` must be a string or an array of strings".into()),
        };
        if types.is_empty() {
            // No type named: the keywords present still constrain whatever
            // value they apply to. Compile each applicable family and
            // conjoin them; feasibility ignores a family whose value kind
            // does not match (see `feasible`).
            let mut parts = Vec::new();
            if obj.contains_key("properties")
                || obj.contains_key("required")
                || obj.contains_key("additionalProperties")
                || obj.contains_key("minProperties")
                || obj.contains_key("maxProperties")
            {
                parts.push(self.object_family(obj, false, depth)?);
            }
            if obj.contains_key("items")
                || obj.contains_key("prefixItems")
                || obj.contains_key("minItems")
                || obj.contains_key("maxItems")
            {
                parts.push(self.array_family(obj, false, depth)?);
            }
            if obj.contains_key("minLength") || obj.contains_key("maxLength") {
                parts.push(Node::Str {
                    min: count(obj, "minLength")?,
                    max: count(obj, "maxLength")?,
                    binds: false,
                });
            }
            return Ok(match parts.len() {
                0 => Node::Any,
                1 => parts.pop().expect("one part"),
                _ => Node::AllOf(parts),
            });
        }
        let mut branches = Vec::new();
        for t in types {
            branches.push(match t {
                "object" => self.object_family(obj, true, depth)?,
                "array" => self.array_family(obj, true, depth)?,
                "string" => Node::Str {
                    min: count(obj, "minLength")?,
                    max: count(obj, "maxLength")?,
                    binds: true,
                },
                "number" => Node::Num {
                    integer: false,
                    binds: true,
                },
                "integer" => Node::Num {
                    integer: true,
                    binds: true,
                },
                "boolean" => Node::Bool,
                "null" => Node::Null,
                other => return Err(format!("unsupported schema type {other:?}")),
            });
        }
        Ok(match branches.len() {
            1 => branches.pop().expect("one branch"),
            _ => Node::AnyOf(branches),
        })
    }

    fn object_family(&mut self, obj: &Map<String, Value>, binds: bool, depth: usize) -> Result<Node, String> {
        let mut props = Vec::new();
        if let Some(p) = obj.get("properties") {
            let p = p
                .as_object()
                .ok_or_else(|| "`properties` must be an object of schemas".to_string())?;
            for (name, sub) in p {
                props.push((name.clone(), self.node(sub, depth + 1)?));
            }
        }
        let required = match obj.get("required") {
            None => Vec::new(),
            Some(Value::Array(names)) => names
                .iter()
                .map(|n| {
                    n.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| "`required` entries must be strings".to_string())
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err("`required` must be an array of strings".into()),
        };
        let additional = match obj.get("additionalProperties") {
            None | Some(Value::Bool(true)) => Additional::Allow,
            Some(Value::Bool(false)) => Additional::Deny,
            Some(sub) => Additional::Schema(Box::new(self.node(sub, depth + 1)?)),
        };
        Ok(Node::Object {
            props,
            required,
            additional,
            min: count(obj, "minProperties")?,
            max: count(obj, "maxProperties")?,
            binds,
        })
    }

    fn array_family(&mut self, obj: &Map<String, Value>, binds: bool, depth: usize) -> Result<Node, String> {
        let mut prefix = Vec::new();
        if let Some(p) = obj.get("prefixItems") {
            let p = p
                .as_array()
                .ok_or_else(|| "`prefixItems` must be an array of schemas".to_string())?;
            for sub in p {
                prefix.push(self.node(sub, depth + 1)?);
            }
        }
        let items = match obj.get("items") {
            None => Some(Box::new(Node::Any)),
            Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(Box::new(Node::Any)),
            Some(sub) => Some(Box::new(self.node(sub, depth + 1)?)),
        };
        Ok(Node::Array {
            prefix,
            items,
            min: count(obj, "minItems")?,
            max: count(obj, "maxItems")?,
            binds,
        })
    }
}

fn count(obj: &Map<String, Value>, key: &str) -> Result<Option<usize>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| format!("`{key}` must be a non-negative integer")),
    }
}

// ---------------------------------------------------------------------------
// Partial values
// ---------------------------------------------------------------------------

/// A JSON value as far as it has been written. The syntax automaton has
/// already vouched that the text is a valid prefix, so the parser here
/// never has to diagnose — only to say how far each node got.
#[derive(Debug, PartialEq)]
enum Partial {
    /// Nothing but whitespace yet.
    Missing,
    /// Decoded content so far, and whether the closing quote arrived. A
    /// trailing partial escape contributes nothing yet.
    Str(String, bool),
    /// Raw number text, and whether a terminator followed it.
    Num(String, bool),
    /// `true` / `false` / `null`, possibly only partly spelled.
    Lit(&'static str),
    Arr(Vec<Partial>, bool),
    Obj(Vec<Entry>, bool),
}

#[derive(Debug, PartialEq)]
struct Entry {
    /// The key, decoded; `key_done` is false while its string is open.
    key: String,
    key_done: bool,
    /// `None` until the colon and a value start arrive.
    value: Option<Partial>,
}

impl Partial {
    fn is_complete(&self) -> bool {
        match self {
            Partial::Missing => false,
            Partial::Str(_, done) | Partial::Arr(_, done) | Partial::Obj(_, done) => *done,
            // A number at the very end of the text may still grow; inside a
            // container the terminator settles it. The top-level value is
            // always a container, so this only matters nested.
            Partial::Num(_, terminated) => *terminated,
            Partial::Lit(word) => matches!(*word, "true" | "false" | "null"),
        }
    }

    /// The finished value, when this partial is complete.
    fn value(&self) -> Option<Value> {
        match self {
            Partial::Str(s, true) => Some(Value::String(s.clone())),
            Partial::Num(text, true) => serde_json::from_str(text).ok(),
            Partial::Lit("true") => Some(Value::Bool(true)),
            Partial::Lit("false") => Some(Value::Bool(false)),
            Partial::Lit("null") => Some(Value::Null),
            Partial::Arr(items, true) => items
                .iter()
                .map(Partial::value)
                .collect::<Option<Vec<_>>>()
                .map(Value::Array),
            Partial::Obj(entries, true) => entries
                .iter()
                .map(|e| Some((e.key.clone(), e.value.as_ref()?.value()?)))
                .collect::<Option<Map<_, _>>>()
                .map(Value::Object),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self
            .bytes
            .get(self.at)
            .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.bytes.get(self.at).copied()
    }

    fn value(&mut self, depth: usize) -> Partial {
        if depth > MAX_DEPTH {
            return Partial::Missing;
        }
        match self.peek() {
            None => Partial::Missing,
            Some(b'{') => self.object(depth + 1),
            Some(b'[') => self.array(depth + 1),
            Some(b'"') => {
                let (s, done) = self.string();
                Partial::Str(s, done)
            }
            Some(b't') => self.literal("true"),
            Some(b'f') => self.literal("false"),
            Some(b'n') => self.literal("null"),
            Some(_) => self.number(),
        }
    }

    fn literal(&mut self, word: &'static str) -> Partial {
        let start = self.at;
        while self
            .bytes
            .get(self.at)
            .is_some_and(u8::is_ascii_alphabetic)
        {
            self.at += 1;
        }
        // The syntax automaton guarantees the spelling is a prefix of the
        // word; report how much of it arrived by slicing the word itself.
        let spelled = (self.at - start).min(word.len());
        Partial::Lit(&word[..spelled])
    }

    fn number(&mut self) -> Partial {
        let start = self.at;
        while self
            .bytes
            .get(self.at)
            .is_some_and(|b| matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'))
        {
            self.at += 1;
        }
        let text = String::from_utf8_lossy(&self.bytes[start..self.at]).into_owned();
        Partial::Num(text, self.at < self.bytes.len())
    }

    /// Decode a string starting at the opening quote. Stops cleanly at a
    /// partial escape: what decoded before it is a true prefix of the
    /// finished string, which is all feasibility needs.
    fn string(&mut self) -> (String, bool) {
        self.at += 1; // opening quote
        let mut out = String::new();
        loop {
            let Some(&b) = self.bytes.get(self.at) else {
                return (out, false);
            };
            match b {
                b'"' => {
                    self.at += 1;
                    return (out, true);
                }
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.at + 1) else {
                        return (out, false);
                    };
                    let simple = match esc {
                        b'"' => Some('"'),
                        b'\\' => Some('\\'),
                        b'/' => Some('/'),
                        b'b' => Some('\u{8}'),
                        b'f' => Some('\u{c}'),
                        b'n' => Some('\n'),
                        b'r' => Some('\r'),
                        b't' => Some('\t'),
                        _ => None,
                    };
                    if let Some(c) = simple {
                        out.push(c);
                        self.at += 2;
                    } else if esc == b'u' {
                        match self.unicode_escape() {
                            Some(c) => out.push(c),
                            None => return (out, false),
                        }
                    } else {
                        // The syntax automaton refused this already; treat
                        // as end-of-input rather than guessing.
                        return (out, false);
                    }
                }
                _ => {
                    // Copy one UTF-8 sequence; the token bytes may split a
                    // character across tokens, in which case the tail is
                    // not yet decodable and the prefix ends before it.
                    let rest = &self.bytes[self.at..];
                    match std::str::from_utf8(rest) {
                        Ok(s) => {
                            let c = s.chars().next().expect("non-empty rest");
                            out.push(c);
                            self.at += c.len_utf8();
                        }
                        Err(e) if e.valid_up_to() > 0 => {
                            let s = std::str::from_utf8(&rest[..e.valid_up_to()])
                                .expect("valid prefix");
                            let c = s.chars().next().expect("non-empty prefix");
                            out.push(c);
                            self.at += c.len_utf8();
                        }
                        Err(_) => return (out, false),
                    }
                }
            }
        }
    }

    /// `\uXXXX` at `self.at`, with surrogate-pair joining. `None` when the
    /// escape is still incomplete.
    fn unicode_escape(&mut self) -> Option<char> {
        let hex = |bytes: &[u8]| -> Option<u32> {
            let digits = bytes.get(..4)?;
            let text = std::str::from_utf8(digits).ok()?;
            u32::from_str_radix(text, 16).ok()
        };
        let first = hex(self.bytes.get(self.at + 2..)?)?;
        self.at += 6;
        if (0xD800..0xDC00).contains(&first) {
            // High surrogate: a `\uDC00`-`\uDFFF` escape may follow. If the
            // text ends here, the character is not decided yet — report
            // incomplete so the prefix stops before it. (The position has
            // already advanced; the caller discards the string either way
            // and re-parses from scratch next token.)
            if self.bytes.get(self.at) == Some(&b'\\')
                && self.bytes.get(self.at + 1) == Some(&b'u')
            {
                if let Some(second) = hex(self.bytes.get(self.at + 2..)?)
                    && (0xDC00..0xE000).contains(&second)
                {
                    self.at += 6;
                    let c = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                    return char::from_u32(c);
                }
            }
            return Some('\u{FFFD}');
        }
        Some(char::from_u32(first).unwrap_or('\u{FFFD}'))
    }

    fn array(&mut self, depth: usize) -> Partial {
        self.at += 1; // [
        let mut items = Vec::new();
        loop {
            match self.peek() {
                None => return Partial::Arr(items, false),
                Some(b']') => {
                    self.at += 1;
                    return Partial::Arr(items, true);
                }
                Some(b',') => {
                    self.at += 1;
                }
                Some(_) => items.push(self.value(depth)),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Partial {
        self.at += 1; // {
        let mut entries: Vec<Entry> = Vec::new();
        loop {
            match self.peek() {
                None => return Partial::Obj(entries, false),
                Some(b'}') => {
                    self.at += 1;
                    return Partial::Obj(entries, true);
                }
                Some(b',') => {
                    self.at += 1;
                }
                Some(b'"') => {
                    let (key, key_done) = self.string();
                    let mut entry = Entry {
                        key,
                        key_done,
                        value: None,
                    };
                    if key_done && self.peek() == Some(b':') {
                        self.at += 1;
                        let v = self.value(depth);
                        if v != Partial::Missing {
                            entry.value = Some(v);
                        }
                    }
                    entries.push(entry);
                }
                Some(_) => return Partial::Obj(entries, false),
            }
        }
    }
}

fn parse_partial(text: &[u8]) -> Partial {
    Parser { bytes: text, at: 0 }.value(0)
}

// ---------------------------------------------------------------------------
// Feasibility
// ---------------------------------------------------------------------------

impl Schema {
    /// Could `partial` still be completed into a document this schema
    /// accepts? For a complete partial this is exact validation.
    fn feasible(&self, node: &Node, partial: &Partial) -> bool {
        self.feasible_at(node, partial, 0)
    }

    fn feasible_at(&self, node: &Node, partial: &Partial, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return false;
        }
        if matches!(partial, Partial::Missing) {
            return !matches!(node, Node::Never);
        }
        match node {
            Node::Any => true,
            Node::Never => false,
            Node::Ref(i) => self
                .defs
                .get(*i)
                .is_some_and(|n| self.feasible_at(n, partial, depth + 1)),
            Node::Enum(values) => values.iter().any(|v| prefix_of(partial, v)),
            Node::Str { min, max, binds } => match partial {
                Partial::Str(s, done) => {
                    let len = s.chars().count();
                    max.is_none_or(|max| len <= max)
                        && (!done || min.is_none_or(|min| len >= min))
                }
                _ => !binds,
            },
            Node::Num { integer, binds } => match partial {
                Partial::Num(text, _) => {
                    !integer || !text.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'))
                }
                _ => !binds,
            },
            Node::Bool => matches!(partial, Partial::Lit(w) if "true".starts_with(*w) || "false".starts_with(*w)),
            Node::Null => matches!(partial, Partial::Lit(w) if "null".starts_with(*w)),
            Node::Object {
                props,
                required,
                additional,
                min,
                max,
                binds,
            } => match partial {
                Partial::Obj(entries, done) => self.object_feasible(
                    props,
                    required,
                    additional,
                    *min,
                    *max,
                    entries,
                    *done,
                    depth + 1,
                ),
                _ => !binds,
            },
            Node::Array {
                prefix,
                items,
                min,
                max,
                binds,
            } => match partial {
                Partial::Arr(elems, done) => {
                    if max.is_some_and(|max| elems.len() > max) {
                        return false;
                    }
                    if *done && min.is_some_and(|min| elems.len() < min) {
                        return false;
                    }
                    elems.iter().enumerate().all(|(i, elem)| {
                        let node = prefix.get(i).or(items.as_deref());
                        node.is_some_and(|n| self.feasible_at(n, elem, depth + 1))
                    })
                }
                _ => !binds,
            },
            Node::AnyOf(nodes) => nodes.iter().any(|n| self.feasible_at(n, partial, depth + 1)),
            Node::OneOf(nodes) => {
                let hits = nodes.iter().filter(|n| self.feasible_at(n, partial, depth + 1)).count();
                if partial.is_complete() {
                    hits == 1
                } else {
                    hits >= 1
                }
            }
            Node::AllOf(nodes) => nodes.iter().all(|n| self.feasible_at(n, partial, depth + 1)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn object_feasible(
        &self,
        props: &[(String, Node)],
        required: &[String],
        additional: &Additional,
        min: Option<usize>,
        max: Option<usize>,
        entries: &[Entry],
        done: bool,
        depth: usize,
    ) -> bool {
        if max.is_some_and(|max| entries.len() > max) {
            return false;
        }
        let mut seen: Vec<&str> = Vec::new();
        for entry in entries {
            if !entry.key_done {
                // A half-written key must still be able to become an
                // allowed, unused key.
                if matches!(additional, Additional::Deny)
                    && !props.iter().any(|(name, _)| {
                        name.starts_with(&entry.key) && !seen.contains(&name.as_str())
                    })
                {
                    return false;
                }
                continue;
            }
            if seen.contains(&entry.key.as_str()) {
                return false; // duplicate key
            }
            seen.push(&entry.key);
            let node = match props.iter().find(|(name, _)| *name == entry.key) {
                Some((_, node)) => Some(node),
                None => match additional {
                    Additional::Allow => None,
                    Additional::Deny => return false,
                    Additional::Schema(node) => Some(&**node),
                },
            };
            if let (Some(node), Some(value)) = (node, &entry.value)
                && !self.feasible_at(node, value, depth)
            {
                return false;
            }
        }
        if done {
            if min.is_some_and(|min| entries.len() < min) {
                return false;
            }
            return required.iter().all(|r| seen.contains(&r.as_str()));
        }
        // Still open: every missing required key must fit under the cap.
        let missing = required
            .iter()
            .filter(|r| !seen.contains(&r.as_str()))
            .count();
        max.is_none_or(|max| entries.len() + missing <= max)
    }
}

/// Is `partial` a prefix of the finished value `value`? The `enum`/`const`
/// test: exact for complete partials, prefix-shaped for half-written ones.
fn prefix_of(partial: &Partial, value: &Value) -> bool {
    if partial.is_complete() {
        return partial.value().as_ref() == Some(value);
    }
    match (partial, value) {
        (Partial::Missing, _) => true,
        (Partial::Str(s, false), Value::String(v)) => v.starts_with(s.as_str()),
        (Partial::Num(text, false), Value::Number(n)) => {
            // Canonical spelling as a prefix target, plus the plain-integer
            // spellings of an integer-valued float (`2` for `2.0`).
            let canon = n.to_string();
            canon.starts_with(text.as_str())
                || n.as_f64().is_some_and(|f| {
                    f.fract() == 0.0 && format!("{}", f as i64).starts_with(text.as_str())
                })
        }
        (Partial::Lit(w), Value::Bool(true)) => "true".starts_with(*w),
        (Partial::Lit(w), Value::Bool(false)) => "false".starts_with(*w),
        (Partial::Lit(w), Value::Null) => "null".starts_with(*w),
        (Partial::Arr(items, false), Value::Array(values)) => {
            items.len() <= values.len()
                && items
                    .iter()
                    .zip(values)
                    .all(|(p, v)| prefix_of(p, v))
        }
        (Partial::Obj(entries, false), Value::Object(map)) => entries.iter().all(|e| {
            if !e.key_done {
                return map.keys().any(|k| k.starts_with(&e.key));
            }
            match map.get(&e.key) {
                None => false,
                Some(v) => e.value.as_ref().is_none_or(|p| prefix_of(p, v)),
            }
        }),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// The constraint
// ---------------------------------------------------------------------------

/// A [`Schema`] lifted to token ids: the syntax automaton vouches for JSON
/// validity, the feasibility test for schema validity, and a token must
/// pass both.
pub struct SchemaConstraint<T: std::ops::Deref<Target = TokenBytes> + Send + Sync> {
    vocab: T,
    schema: Arc<Schema>,
    syntax: Json,
    /// Everything accepted so far; re-parsed per candidate test (see the
    /// module comment for why that is the right trade here).
    text: Vec<u8>,
}

impl<T: std::ops::Deref<Target = TokenBytes> + Send + Sync> SchemaConstraint<T> {
    #[must_use]
    pub fn new(vocab: T, schema: Arc<Schema>) -> Self {
        Self {
            vocab,
            schema,
            syntax: Json::new(),
            text: Vec::new(),
        }
    }

    fn admits(&self, bytes: &[u8]) -> bool {
        if !self.syntax.accepts(bytes) {
            return false;
        }
        let mut text = self.text.clone();
        text.extend_from_slice(bytes);
        let partial = parse_partial(&text);
        self.schema.feasible(&self.schema.root, &partial)
    }
}

impl<T: std::ops::Deref<Target = TokenBytes> + Send + Sync> Constraint for SchemaConstraint<T> {
    fn allows(&self, id: u32) -> bool {
        self.vocab.get(id).is_some_and(|bytes| self.admits(bytes))
    }

    fn accept(&mut self, id: u32) {
        let bytes = self
            .vocab
            .get(id)
            .expect("accept called with a token the constraint rejected");
        let ok = self.syntax.feed(bytes);
        debug_assert!(ok, "accept called with a token the constraint rejected");
        self.text.extend_from_slice(bytes);
    }

    fn is_complete(&self) -> bool {
        self.syntax.is_complete()
            && self
                .schema
                .feasible(&self.schema.root, &parse_partial(&self.text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema(doc: Value) -> Arc<Schema> {
        Schema::compile(&doc).expect("schema compiles")
    }

    /// Feed `text` byte-prefix by byte-prefix: every prefix must be
    /// admitted, which is the property decoding relies on.
    fn admits_all(schema: &Schema, text: &str) -> bool {
        // One machine fed once per byte: at step n the syntax state covers
        // prefix[..n - 1], so only the new byte is applied. (Replaying the
        // whole prefix onto the carried state double-applied every earlier
        // byte and rejected any valid text at its second `{`.)
        let mut syntax = Json::new();
        (0..=text.len()).all(|n| {
            if n > 0 && !syntax.step(text.as_bytes()[n - 1]) {
                return false;
            }
            schema.feasible(&schema.root, &parse_partial(&text.as_bytes()[..n]))
        })
    }

    #[test]
    fn object_with_required_and_typed_properties() {
        let s = schema(json!({
            "type": "object",
            "properties": {
                "calories": {"type": "integer"},
                "name": {"type": "string", "maxLength": 5}
            },
            "required": ["calories"],
            "additionalProperties": false
        }));
        assert!(admits_all(&s, r#"{"calories": 412, "name": "egg"}"#));
        assert!(admits_all(&s, r#"{"name": "egg", "calories": 412}"#), "any key order");
        assert!(!admits_all(&s, r#"{"name": "egg"}"#), "required missing at close");
        assert!(!admits_all(&s, r#"{"calories": 4.5}"#), "integer spelled with a fraction");
        assert!(!admits_all(&s, r#"{"calories": "412"}"#), "string where integer belongs");
        assert!(!admits_all(&s, r#"{"calories": 1, "extra": 2}"#), "additional property");
        assert!(!admits_all(&s, r#"{"calories": 1, "calories": 2}"#), "duplicate key");
        assert!(!admits_all(&s, r#"{"name": "omelette", "calories": 1}"#), "maxLength");
        // A half-written key that can become no allowed key is refused
        // immediately, not at the closing quote.
        assert!(!admits_all(&s, r#"{"calx"#));
        assert!(admits_all(&s, r#"{"cal"#));
    }

    #[test]
    fn arrays_enums_and_nullable() {
        let s = schema(json!({
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"enum": ["hot", "cold"]}, "minItems": 1, "maxItems": 2},
                "note": {"type": ["string", "null"]}
            },
            "required": ["tags"]
        }));
        assert!(admits_all(&s, r#"{"tags": ["hot"], "note": null}"#));
        assert!(admits_all(&s, r#"{"tags": ["cold", "hot"], "note": "x"}"#));
        assert!(!admits_all(&s, r#"{"tags": []}"#), "minItems");
        assert!(!admits_all(&s, r#"{"tags": ["hot", "cold", "hot"]}"#), "maxItems");
        assert!(!admits_all(&s, r#"{"tags": ["warm"]}"#), "enum member only");
        assert!(!admits_all(&s, r#"{"tags": ["hot"], "note": 3}"#), "nullable is not any");
    }

    #[test]
    fn refs_anyof_and_additional_schema() {
        let s = schema(json!({
            "$defs": {"pos": {"type": "integer"}},
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/pos"}},
            "additionalProperties": {"type": "string"}
        }));
        assert!(admits_all(&s, r#"{"a": 1, "b": "x"}"#));
        assert!(!admits_all(&s, r#"{"a": "x"}"#));
        assert!(!admits_all(&s, r#"{"b": 2}"#), "additional values are strings");

        let s = schema(json!({
            "anyOf": [
                {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false},
                {"type": "array", "items": {"type": "boolean"}}
            ]
        }));
        assert!(admits_all(&s, r#"{"x": 1}"#));
        assert!(admits_all(&s, r#"[true, false]"#));
        assert!(!admits_all(&s, r#"{"y": 1}"#));
        assert!(!admits_all(&s, r#"[1]"#));
    }

    #[test]
    fn unsupported_keywords_are_refused_by_name() {
        for doc in [
            json!({"type": "object", "properties": {"a": {"type": "string", "pattern": "^x"}}}),
            json!({"type": "object", "properties": {"a": {"type": "number", "minimum": 0}}}),
            json!({"type": "object", "not": {"required": ["a"]}}),
            json!({"type": "string"}),
            json!({"$ref": "https://example.com/schema.json"}),
        ] {
            let err = Schema::compile(&doc).expect_err("must refuse");
            assert!(!err.is_empty(), "{doc} refused without a reason");
        }
        let err = Schema::compile(&json!({"type": "object", "properties": {"a": {"type": "string", "format": "date-time"}}}))
            .expect_err("format refused");
        assert!(err.contains("format"), "the refusal names the keyword: {err}");
    }

    #[test]
    fn token_constraint_walks_a_schema_document() {
        // Byte-level toy vocabulary, as in the JSON constraint's tests.
        let pieces: Vec<Option<Box<[u8]>>> = [
            Some(&b"{"[..]),
            Some(&b"}"[..]),
            Some(&b"\"kcal\""[..]),
            Some(&b":"[..]),
            Some(&b"412"[..]),
            Some(&b"\"egg\""[..]),
            None,
        ]
        .into_iter()
        .map(|p| p.map(<[u8]>::to_vec).map(Vec::into_boxed_slice))
        .collect();
        let vocab = TokenBytes::from_pieces(pieces);
        let s = schema(json!({
            "type": "object",
            "properties": {"kcal": {"type": "integer"}},
            "required": ["kcal"],
            "additionalProperties": false
        }));
        let mut c = SchemaConstraint::new(&vocab, s);
        assert!(c.allows(0));
        c.accept(0);
        assert!(!c.allows(1), "required key missing: cannot close yet");
        assert!(c.allows(2));
        c.accept(2);
        c.accept(3);
        assert!(!c.allows(5), "a string where the schema wants an integer");
        assert!(!c.allows(6), "specials are never allowed");
        assert!(c.allows(4));
        c.accept(4);
        assert!(!c.is_complete());
        assert!(c.allows(1));
        c.accept(1);
        assert!(c.is_complete());
    }

    #[test]
    fn deeply_nested_schema_returns_error_instead_of_stack_overflow() {
        let mut doc = json!({"type": "string"});
        for _ in 0..=MAX_DEPTH + 4 {
            doc = json!({
                "type": "object",
                "properties": { "nested": doc }
            });
        }
        let err = Schema::compile(&doc).expect_err("deeply nested schema must be rejected");
        assert!(err.contains("depth"), "expected depth error, got: {err}");
    }

    #[test]
    fn recursive_ref_schema_terminates_without_stack_overflow() {
        // Recursive linked-list schema: compiles and validates bounded nesting.
        let s = schema(json!({
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "next": {"$ref": "#/$defs/node"}
                    },
                    "required": ["val"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/node"
        }));
        assert!(admits_all(&s, r#"{"val": 1, "next": {"val": 2}}"#));
        assert!(!admits_all(&s, r#"{"val": "bad"}"#));

        // Direct self-referential `$ref` cycle: rejected as non-container
        // without overflowing the stack.
        let direct_cycle = json!({
            "$defs": { "loop": { "$ref": "#/$defs/loop" } },
            "$ref": "#/$defs/loop"
        });
        assert!(Schema::compile(&direct_cycle).is_err());

        // Self-referential cycle reachable through `anyOf`: compiles, and
        // feasibility terminates cleanly without stack overflow.
        let cycle_anyof = schema(json!({
            "$defs": {
                "loop": {
                    "anyOf": [
                        { "$ref": "#/$defs/loop" },
                        { "type": "object", "properties": { "x": { "type": "integer" } }, "additionalProperties": false }
                    ]
                }
            },
            "$ref": "#/$defs/loop"
        }));
        assert!(admits_all(&cycle_anyof, r#"{"x": 1}"#));
        assert!(!admits_all(&cycle_anyof, r#"{"x": "nope"}"#));
    }
}
