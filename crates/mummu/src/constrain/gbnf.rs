//! GBNF grammars (llama.cpp's convention) as a decoding constraint: the
//! general-grammar half of [`super`], beside the JSON syntax automaton and
//! the JSON Schema feasibility test in [`super::schema`].
//!
//! **Recognition** is Earley's algorithm over bytes: the constraint holds
//! one Earley set per byte position accepted so far, a candidate token is
//! allowed iff scanning its bytes keeps the current set non-empty, and the
//! document is complete when the `root` production has been recognised
//! from position 0. Earley handles the left recursion and ambiguity real
//! GBNF grammars use, where a recursive-descent matcher would loop. The
//! sets grow with output length, which is the right trade for structured
//! output and the wrong one for constraining a novel; grammars here guard
//! tool calls and record shapes, not prose.
//!
//! **The language accepted** is the GBNF in the wild: `name ::= …` rules,
//! alternation, groups, `*` `+` `?` `{m}` `{m,}` `{m,n}` repetition,
//! string literals with the usual escapes, character classes with ranges
//! and negation, and `#` comments. Matching is byte-level: literals match
//! their UTF-8 bytes, and a character class is a set of byte ranges, so a
//! range reaching past U+00FF is refused by name at compile time rather
//! than silently matching the wrong bytes. A negated class matches any
//! byte outside its ranges, UTF-8 continuation bytes included — the same
//! reading a byte-level grammar gives `[^"]` in practice.
//!
//! There is no server surface for a grammar yet (llama.cpp exposes one as
//! a `grammar` field on its completion endpoint; mummu's surfaces speak
//! `format`/`response_format`). This is the library constraint such a
//! surface would arm, and what forced tool-call syntax would build on.

use std::collections::HashSet;
use std::sync::Arc;

use super::{Constraint, TokenBytes};

/// A compiled GBNF grammar. Compile once, arm per decode.
#[derive(Debug)]
pub struct Gbnf {
    prods: Vec<Prod>,
    /// Productions by left-hand side, for Earley prediction.
    by_lhs: Vec<Vec<usize>>,
    root: usize,
    /// Kept for debugging a compiled grammar; recognition needs only ids.
    #[allow(dead_code)]
    names: Vec<String>,
}

#[derive(Debug)]
struct Prod {
    lhs: usize,
    terms: Vec<Term>,
}

#[derive(Debug, Clone)]
enum Term {
    Byte(u8),
    Class { negated: bool, ranges: Vec<(u8, u8)> },
    Rule(usize),
}

impl Term {
    fn matches(&self, byte: u8) -> bool {
        match self {
            Term::Byte(b) => *b == byte,
            Term::Class { negated, ranges } => {
                ranges.iter().any(|(lo, hi)| *lo <= byte && byte <= *hi) != *negated
            }
            Term::Rule(_) => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

struct Builder {
    names: Vec<String>,
    prods: Vec<Prod>,
}

impl Builder {
    fn rule_id(&mut self, name: &str) -> usize {
        match self.names.iter().position(|n| n == name) {
            Some(i) => i,
            None => {
                self.names.push(name.to_string());
                self.names.len() - 1
            }
        }
    }

    fn fresh(&mut self) -> usize {
        let name = format!("#{}", self.names.len());
        self.rule_id(&name)
    }

    fn prod(&mut self, lhs: usize, terms: Vec<Term>) {
        self.prods.push(Prod { lhs, terms });
    }
}

struct Lexer<'a> {
    text: &'a [u8],
    at: usize,
}

impl Lexer<'_> {
    /// Skip whitespace and `#` comments.
    fn skip(&mut self) {
        loop {
            match self.text.get(self.at) {
                Some(b) if b.is_ascii_whitespace() => self.at += 1,
                Some(b'#') => {
                    while self.text.get(self.at).is_some_and(|b| *b != b'\n') {
                        self.at += 1;
                    }
                }
                _ => return,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.text.get(self.at).copied()
    }

    fn eat(&mut self, want: &[u8]) -> bool {
        self.skip();
        if self.text[self.at..].starts_with(want) {
            self.at += want.len();
            true
        } else {
            false
        }
    }

    fn name(&mut self) -> Option<String> {
        self.skip();
        let start = self.at;
        while self
            .text
            .get(self.at)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
        {
            self.at += 1;
        }
        (self.at > start).then(|| String::from_utf8_lossy(&self.text[start..self.at]).into_owned())
    }

    /// One escaped or plain character inside a literal or class, as a
    /// Unicode scalar. The caller decides what byte ranges it may become.
    fn char(&mut self) -> Result<char, String> {
        let rest = &self.text[self.at..];
        let s = std::str::from_utf8(rest).map_err(|_| "grammar is not valid UTF-8".to_string())?;
        let mut chars = s.chars();
        let c = chars.next().ok_or("unexpected end of grammar")?;
        self.at += c.len_utf8();
        if c != '\\' {
            return Ok(c);
        }
        let esc = chars.next().ok_or("dangling escape at end of grammar")?;
        self.at += esc.len_utf8();
        match esc {
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'x' => self.hex(2),
            'u' => self.hex(4),
            'U' => self.hex(8),
            other => Ok(other),
        }
    }

    fn hex(&mut self, digits: usize) -> Result<char, String> {
        let text = self
            .text
            .get(self.at..self.at + digits)
            .ok_or("truncated hex escape in grammar")?;
        let text = std::str::from_utf8(text).map_err(|_| "bad hex escape in grammar")?;
        let value =
            u32::from_str_radix(text, 16).map_err(|_| format!("bad hex escape \\x{text}"))?;
        self.at += digits;
        char::from_u32(value).ok_or_else(|| format!("escape \\x{text} is not a character"))
    }
}

impl Gbnf {
    /// Compile GBNF source. The error names the construct or line that
    /// failed, so a caller can hand it back to whoever supplied the
    /// grammar.
    pub fn compile(source: &str) -> Result<Arc<Self>, String> {
        let mut lx = Lexer {
            text: source.as_bytes(),
            at: 0,
        };
        let mut b = Builder {
            names: Vec::new(),
            prods: Vec::new(),
        };
        let mut defined: Vec<bool> = Vec::new();
        while lx.peek().is_some() {
            let name = lx
                .name()
                .ok_or_else(|| format!("expected a rule name at byte {}", lx.at))?;
            if !lx.eat(b"::=") {
                return Err(format!("expected `::=` after rule name {name:?}"));
            }
            let lhs = b.rule_id(&name);
            if defined.len() <= lhs {
                defined.resize(lhs + 1, false);
            }
            if defined[lhs] {
                return Err(format!("rule {name:?} is defined twice"));
            }
            defined[lhs] = true;
            let alts = alternatives(&mut lx, &mut b)?;
            for terms in alts {
                b.prod(lhs, terms);
            }
        }
        let root = b
            .names
            .iter()
            .position(|n| n == "root")
            .ok_or("the grammar defines no `root` rule")?;
        for (i, name) in b.names.iter().enumerate() {
            if !name.starts_with('#') && !defined.get(i).copied().unwrap_or(false) {
                return Err(format!("rule {name:?} is used but never defined"));
            }
        }
        let mut by_lhs = vec![Vec::new(); b.names.len()];
        for (i, prod) in b.prods.iter().enumerate() {
            by_lhs[prod.lhs].push(i);
        }
        Ok(Arc::new(Self {
            prods: b.prods,
            by_lhs,
            root,
            names: b.names,
        }))
    }
}

/// `a b | c` up to the next rule definition or end of input. A sequence
/// ends at `|`, `)`, a following `name ::=` (the next rule), or EOF.
fn alternatives(lx: &mut Lexer, b: &mut Builder) -> Result<Vec<Vec<Term>>, String> {
    let mut alts = vec![sequence(lx, b)?];
    while lx.eat(b"|") {
        alts.push(sequence(lx, b)?);
    }
    Ok(alts)
}

fn sequence(lx: &mut Lexer, b: &mut Builder) -> Result<Vec<Term>, String> {
    let mut terms = Vec::new();
    loop {
        match lx.peek() {
            None | Some(b'|' | b')') => return Ok(terms),
            Some(_) => {
                // `name ::=` opens the next rule; a bare name is a
                // reference. Look ahead without committing.
                let save = lx.at;
                if let Some(name) = lx.name() {
                    if lx.eat(b"::=") {
                        lx.at = save;
                        return Ok(terms);
                    }
                    let id = b.rule_id(&name);
                    terms.push(repeat(lx, b, Term::Rule(id))?);
                } else {
                    terms.extend(term(lx, b)?);
                }
            }
        }
    }
}

/// One term with its repetition suffix, desugared into auxiliary rules.
/// Returns the terms to splice into the enclosing sequence (a literal is
/// several byte terms; a repeated term is one auxiliary reference).
fn term(lx: &mut Lexer, b: &mut Builder) -> Result<Vec<Term>, String> {
    match lx.peek() {
        Some(b'"') => {
            lx.at += 1;
            let mut bytes = Vec::new();
            loop {
                match lx.text.get(lx.at) {
                    None => return Err("unterminated string literal in grammar".into()),
                    Some(b'"') => {
                        lx.at += 1;
                        break;
                    }
                    Some(_) => {
                        let c = lx.char()?;
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            // Repetition binds to the whole literal: `"ab"+` repeats both
            // bytes, so a multi-byte literal needs its own rule first.
            if bytes.len() != 1 && has_repetition(lx) {
                let aux = b.fresh();
                b.prod(aux, bytes.into_iter().map(Term::Byte).collect());
                return Ok(vec![repeat(lx, b, Term::Rule(aux))?]);
            }
            let mut terms: Vec<Term> = bytes.into_iter().map(Term::Byte).collect();
            if let Some(last) = terms.pop() {
                terms.push(repeat(lx, b, last)?);
            }
            Ok(terms)
        }
        Some(b'[') => {
            let class = char_class(lx)?;
            Ok(vec![repeat(lx, b, class)?])
        }
        Some(b'(') => {
            lx.at += 1;
            let alts = alternatives(lx, b)?;
            if !lx.eat(b")") {
                return Err("expected `)` to close a group in the grammar".into());
            }
            let aux = b.fresh();
            for terms in alts {
                b.prod(aux, terms);
            }
            Ok(vec![repeat(lx, b, Term::Rule(aux))?])
        }
        other => Err(format!(
            "unexpected {} in grammar at byte {}",
            other.map_or("end of input".to_string(), |c| format!("{:?}", c as char)),
            lx.at
        )),
    }
}

fn has_repetition(lx: &mut Lexer) -> bool {
    matches!(lx.peek(), Some(b'*' | b'+' | b'?' | b'{'))
}

/// Apply a `*`/`+`/`?`/`{m,n}` suffix to `term`, returning the term to use
/// in its place. Bounded repetition unrolls into a chain of auxiliaries;
/// the cap keeps a hostile `{0,100000}` from compiling forever.
fn repeat(lx: &mut Lexer, b: &mut Builder, term: Term) -> Result<Term, String> {
    let (min, max) = match lx.peek() {
        Some(b'*') => {
            lx.at += 1;
            (0, None)
        }
        Some(b'+') => {
            lx.at += 1;
            (1, None)
        }
        Some(b'?') => {
            lx.at += 1;
            (0, Some(1))
        }
        Some(b'{') => {
            lx.at += 1;
            let min = count(lx)?;
            let max = if lx.eat(b",") {
                if lx.peek() == Some(b'}') {
                    None
                } else {
                    Some(count(lx)?)
                }
            } else {
                Some(min)
            };
            if !lx.eat(b"}") {
                return Err("expected `}` after a repetition count in the grammar".into());
            }
            (min, max)
        }
        _ => return Ok(term),
    };
    if min > 1024 || max.is_some_and(|max| max > 1024 || max < min) {
        return Err(format!(
            "repetition {{{min},{}}} is out of range (counts cap at 1024)",
            max.map_or_else(String::new, |m| m.to_string())
        ));
    }
    // aux ::= term aux | <empty>, then splice `min` copies and the
    // optional tail. For a bounded max the tail is a chain of optionals.
    let aux = b.fresh();
    match max {
        None => {
            b.prod(aux, vec![term.clone(), Term::Rule(aux)]);
            b.prod(aux, Vec::new());
            let mut terms = vec![term; min];
            terms.push(Term::Rule(aux));
            splice(b, terms)
        }
        Some(max) => {
            let mut terms = vec![term.clone(); min];
            // (term (term …)?)? nested from the inside out.
            let mut tail = b.fresh();
            b.prod(tail, Vec::new());
            for _ in min..max {
                let next = b.fresh();
                b.prod(next, vec![term.clone(), Term::Rule(tail)]);
                b.prod(next, Vec::new());
                tail = next;
            }
            terms.push(Term::Rule(tail));
            splice(b, terms)
        }
    }
}

/// A sequence that must become a single term gets its own rule.
fn splice(b: &mut Builder, mut terms: Vec<Term>) -> Result<Term, String> {
    match terms.len() {
        1 => Ok(terms.pop().expect("one term")),
        _ => {
            let aux = b.fresh();
            b.prod(aux, terms);
            Ok(Term::Rule(aux))
        }
    }
}

fn count(lx: &mut Lexer) -> Result<usize, String> {
    lx.skip();
    let start = lx.at;
    while lx.text.get(lx.at).is_some_and(u8::is_ascii_digit) {
        lx.at += 1;
    }
    std::str::from_utf8(&lx.text[start..lx.at])
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "expected a repetition count in the grammar".to_string())
}

fn char_class(lx: &mut Lexer) -> Result<Term, String> {
    lx.at += 1; // [
    let negated = lx.eat(b"^");
    let mut ranges = Vec::new();
    let mut first = true;
    loop {
        match lx.text.get(lx.at) {
            None => return Err("unterminated character class in grammar".into()),
            Some(b']') if !first => {
                lx.at += 1;
                break;
            }
            Some(_) => {
                first = false;
                let lo = lx.char()?;
                // A `-` forms a range only when a character follows it
                // that is not the closing bracket.
                let hi = if lx.text.get(lx.at) == Some(&b'-')
                    && lx.text.get(lx.at + 1).is_some_and(|c| *c != b']')
                {
                    lx.at += 1;
                    lx.char()?
                } else {
                    lo
                };
                if lo as u32 > 0xFF || hi as u32 > 0xFF {
                    return Err(format!(
                        "character class range {lo:?}-{hi:?} reaches past U+00FF — \
                         this grammar matcher is byte-level"
                    ));
                }
                ranges.push((lo as u8, hi as u8));
            }
        }
    }
    Ok(Term::Class { negated, ranges })
}

// ---------------------------------------------------------------------------
// Earley recognition
// ---------------------------------------------------------------------------

/// An Earley item: production, dot position, and the byte position the
/// production started at.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Item {
    prod: usize,
    dot: usize,
    origin: usize,
}

impl Gbnf {
    /// The initial Earley set: every `root` production, predicted out.
    fn start(&self) -> Vec<HashSet<Item>> {
        let mut sets = vec![HashSet::new()];
        for &prod in &self.by_lhs[self.root] {
            sets[0].insert(Item {
                prod,
                dot: 0,
                origin: 0,
            });
        }
        self.close(&mut sets, 0);
        sets
    }

    /// Prediction and completion closure of set `at`.
    fn close(&self, sets: &mut [HashSet<Item>], at: usize) {
        let mut work: Vec<Item> = sets[at].iter().copied().collect();
        while let Some(item) = work.pop() {
            let prod = &self.prods[item.prod];
            match prod.terms.get(item.dot) {
                Some(Term::Rule(next)) => {
                    for &p in &self.by_lhs[*next] {
                        let predicted = Item {
                            prod: p,
                            dot: 0,
                            origin: at,
                        };
                        if sets[at].insert(predicted) {
                            work.push(predicted);
                        }
                    }
                    // A nullable rule may already have completed at this
                    // position before this item predicted it; completion
                    // below only fires for items added afterwards, so
                    // check for an existing completion directly.
                    let done: Vec<Item> = sets[at]
                        .iter()
                        .copied()
                        .filter(|i| {
                            i.origin == at
                                && self.prods[i.prod].lhs == *next
                                && i.dot == self.prods[i.prod].terms.len()
                        })
                        .collect();
                    for _ in done {
                        let advanced = Item {
                            dot: item.dot + 1,
                            ..item
                        };
                        if sets[at].insert(advanced) {
                            work.push(advanced);
                        }
                    }
                }
                None => {
                    // Completed: advance everything in the origin set that
                    // was waiting for this rule.
                    let lhs = prod.lhs;
                    let waiting: Vec<Item> = sets[item.origin]
                        .iter()
                        .copied()
                        .filter(|i| {
                            matches!(self.prods[i.prod].terms.get(i.dot), Some(Term::Rule(r)) if *r == lhs)
                        })
                        .collect();
                    for w in waiting {
                        let advanced = Item {
                            dot: w.dot + 1,
                            ..w
                        };
                        if sets[at].insert(advanced) {
                            work.push(advanced);
                        }
                    }
                }
                Some(_) => {}
            }
        }
    }

    /// Scan one byte from the last set; `None` when no item survives.
    fn scan(&self, sets: &mut Vec<HashSet<Item>>, byte: u8) -> bool {
        let at = sets.len() - 1;
        let mut next = HashSet::new();
        for item in &sets[at] {
            let prod = &self.prods[item.prod];
            if let Some(term) = prod.terms.get(item.dot)
                && term.matches(byte)
            {
                next.insert(Item {
                    dot: item.dot + 1,
                    ..*item
                });
            }
        }
        if next.is_empty() {
            return false;
        }
        sets.push(next);
        let at = sets.len() - 1;
        self.close(sets, at);
        true
    }

    fn complete(&self, sets: &[HashSet<Item>]) -> bool {
        sets.last().is_some_and(|set| {
            set.iter().any(|i| {
                i.origin == 0
                    && self.prods[i.prod].lhs == self.root
                    && i.dot == self.prods[i.prod].terms.len()
            })
        })
    }
}

/// A [`Gbnf`] lifted to token ids through a [`TokenBytes`] table.
pub struct GbnfConstraint<T: std::ops::Deref<Target = TokenBytes> + Send + Sync> {
    vocab: T,
    grammar: Arc<Gbnf>,
    sets: Vec<HashSet<Item>>,
}

impl<T: std::ops::Deref<Target = TokenBytes> + Send + Sync> GbnfConstraint<T> {
    #[must_use]
    pub fn new(vocab: T, grammar: Arc<Gbnf>) -> Self {
        let sets = grammar.start();
        Self {
            vocab,
            grammar,
            sets,
        }
    }
}

impl<T: std::ops::Deref<Target = TokenBytes> + Send + Sync> Constraint for GbnfConstraint<T> {
    fn allows(&self, id: u32) -> bool {
        self.vocab.get(id).is_some_and(|bytes| {
            let mut sets = self.sets.clone();
            bytes.iter().all(|&b| self.grammar.scan(&mut sets, b))
        })
    }

    fn accept(&mut self, id: u32) {
        let bytes = self
            .vocab
            .get(id)
            .expect("accept called with a token the constraint rejected");
        for &b in bytes {
            let ok = self.grammar.scan(&mut self.sets, b);
            debug_assert!(ok, "accept called with a token the constraint rejected");
        }
    }

    fn is_complete(&self) -> bool {
        self.grammar.complete(&self.sets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admits(grammar: &Gbnf, text: &str) -> bool {
        let mut sets = grammar.start();
        text.bytes().all(|b| grammar.scan(&mut sets, b))
    }

    fn accepts(grammar: &Gbnf, text: &str) -> bool {
        let mut sets = grammar.start();
        text.bytes().all(|b| grammar.scan(&mut sets, b)) && grammar.complete(&sets)
    }

    #[test]
    fn tool_call_shape() {
        let g = Gbnf::compile(
            r#"
            root ::= "<tool_call>" name "</tool_call>"
            name ::= [a-z] [a-z0-9_-]*
            "#,
        )
        .expect("compiles");
        assert!(accepts(&g, "<tool_call>get_weather</tool_call>"));
        assert!(admits(&g, "<tool_call>get_wea"));
        assert!(!admits(&g, "<tool_call>Get</tool_call>"), "uppercase refused");
        assert!(!admits(&g, "sure, <tool_call>"), "no prose before the call");
        assert!(!accepts(&g, "<tool_call>get</tool_call>extra"), "nothing after");
    }

    #[test]
    fn alternation_groups_and_bounds() {
        let g = Gbnf::compile(
            r#"
            root ::= ("yes" | "no") ("!"{1,3})?
            "#,
        )
        .expect("compiles");
        assert!(accepts(&g, "yes"));
        assert!(accepts(&g, "no!!"));
        assert!(!admits(&g, "yes!!!!"), "at most three");
        assert!(!admits(&g, "maybe"));
    }

    #[test]
    fn left_recursion_and_nullable_rules() {
        // Earley's reason to exist: a left-recursive list and a rule that
        // can vanish.
        let g = Gbnf::compile(
            r#"
            root ::= list
            list ::= list "," item | item
            item ::= [0-9]+
            "#,
        )
        .expect("compiles");
        assert!(accepts(&g, "1,22,333"));
        assert!(!admits(&g, "1,,2"));
        assert!(!accepts(&g, "1,"));

        let g = Gbnf::compile(
            r#"
            root ::= "a" maybe "z"
            maybe ::= "b" | ""
            "#,
        )
        .expect("compiles");
        assert!(accepts(&g, "az"));
        assert!(accepts(&g, "abz"));
    }

    #[test]
    fn classes_negation_and_escapes() {
        let g = Gbnf::compile(
            r#"
            root ::= "\"" [^"\\]* "\"" "\n"
            "#,
        )
        .expect("compiles");
        assert!(accepts(&g, "\"hello world\"\n"));
        assert!(!admits(&g, "\"he\"llo\""), "quote ends the string");
    }

    #[test]
    fn bad_grammars_are_refused_by_name() {
        assert!(Gbnf::compile("root ::= missing").is_err(), "undefined rule");
        assert!(Gbnf::compile("other ::= \"x\"").is_err(), "no root");
        assert!(Gbnf::compile("root ::= \"x\"\nroot ::= \"y\"").is_err(), "defined twice");
        assert!(Gbnf::compile("root ::= [a-\u{3c9}]").is_err(), "class past U+00FF");
        assert!(Gbnf::compile("root ::= \"x\"{0,99999}").is_err(), "repetition cap");
    }

    #[test]
    fn token_constraint_walks_a_grammar() {
        let pieces: Vec<Option<Box<[u8]>>> = [
            Some(&b"yes"[..]),
            Some(&b"no"[..]),
            Some(&b"!"[..]),
            Some(&b" maybe"[..]),
            None,
        ]
        .into_iter()
        .map(|p| p.map(<[u8]>::to_vec).map(Vec::into_boxed_slice))
        .collect();
        let vocab = TokenBytes::from_pieces(pieces);
        let g = Gbnf::compile("root ::= (\"yes\" | \"no\") \"!\"?").expect("compiles");
        let mut c = GbnfConstraint::new(&vocab, g);
        assert!(!c.allows(3), "prose refused");
        assert!(!c.allows(4), "specials refused");
        assert!(c.allows(0));
        c.accept(0);
        assert!(c.is_complete(), "the bare answer completes");
        assert!(c.allows(2), "the optional mark may still come");
        c.accept(2);
        assert!(c.is_complete());
        assert!(!c.allows(2), "but only once");
    }
}
