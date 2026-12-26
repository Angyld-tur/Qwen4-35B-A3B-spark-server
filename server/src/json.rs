//! Forced JSON (`response_format`): decides which tokens may follow so that the answer is JSON and matches a schema.
//!
//! A schema becomes a set of nodes. The state of an answer is a set of stacks (one per way of reading what was written so far), advanced byte by
//! byte. Whatever cannot be guaranteed is refused when the request arrives instead of being ignored.
use regex_automata::{dfa::{dense, Automaton, StartKind}, util::{primitives::StateID, start, syntax}, Anchored, MatchKind};
use serde_json::{Map, Value};
use std::{collections::{HashMap, HashSet}, sync::Arc};

/// An automaton over whole strings, its first state and the states from which a match can still be reached (it reports matches one byte late,
/// so a state that is not dead may still lead nowhere).
type Dfa = (dense::DFA<Vec<u32>>, StateID, HashSet<StateID>);
const U: i128 = 1_000_000_000_000; // numbers with bounds are compared in units of 1e-12
const INF: i128 = i128::MAX / 4;
const DEPTH: usize = 160; // frames of a stack

enum Node {
    Any,
    Str { dfa: Option<Dfa>, min: usize, max: usize },
    /// Bounds in units, inclusive; `bound` says whether there are any.
    Num { int: bool, bound: bool, lo: i128, hi: i128 },
    Lit(Vec<Vec<u8>>),
    /// Properties in the order of the schema (quoted key, plain key, value, required), then further keys with values of `extra`.
    Obj { props: Vec<(Vec<u8>, String, usize, bool)>, extra: Option<usize>, min: usize, max: usize },
    Arr { prefix: Vec<usize>, item: Option<usize>, min: usize, max: usize },
    Alt(Vec<usize>),
}
pub struct Schema { nodes: Vec<Node>, root: usize }
const ANY: usize = 0; const STR: usize = 1; const NUM: usize = 2; const TRUE: usize = 3; const FALSE: usize = 4; const NULL: usize = 5; const OBJ: usize = 6; const ARR: usize = 7;

// ---- compiling a schema ----
struct Build<'a> { nodes: Vec<Node>, root: &'a Value, refs: HashMap<String, usize>, depth: usize }
type Res<T> = Result<T, String>;
fn no<T>(m: impl std::fmt::Display) -> Res<T> { Err(format!("response_format: {m}")) }
const UNSUPPORTED: [&str; 14] = ["not", "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies", "patternProperties", "propertyNames", "unevaluatedProperties", "unevaluatedItems", "contains", "multipleOf", "uniqueItems"];
const TYPES: [(&str, &[&str]); 6] = [("object", &["properties", "additionalProperties", "required", "minProperties", "maxProperties"]), ("array", &["items", "prefixItems", "minItems", "maxItems"]), ("string", &["pattern", "minLength", "maxLength", "format"]), ("number", &["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]), ("integer", &[]), ("boolean", &[])];

impl Schema {
    /// Any JSON object.
    pub fn object() -> Arc<Schema> { Arc::new(Schema { nodes: basic(), root: OBJ }) }
    pub fn compile(v: &Value) -> Res<Arc<Schema>> {
        let mut b = Build { nodes: basic(), root: v, refs: HashMap::new(), depth: 0 }; let root = b.node(v)?; b.finite(root)?;
        Ok(Arc::new(Schema { nodes: b.nodes, root }))
    }
}
fn basic() -> Vec<Node> {
    let lit = |s: &str| Node::Lit(vec![s.into()]);
    vec![Node::Any, Node::Str { dfa: None, min: 0, max: usize::MAX }, Node::Num { int: false, bound: false, lo: -INF, hi: INF }, lit("true"), lit("false"), lit("null"), Node::Obj { props: vec![], extra: Some(ANY), min: 0, max: usize::MAX }, Node::Arr { prefix: vec![], item: Some(ANY), min: 0, max: usize::MAX }]
}
impl Build<'_> {
    fn add(&mut self, n: Node) -> usize { self.nodes.push(n); self.nodes.len() - 1 }
    fn resolve(&self, r: &str) -> Res<Value> {
        let Some(p) = r.strip_prefix('#') else { return no(format!("only references within the schema are supported, not `{r}`")) };
        match self.root.pointer(p) { Some(v) => Ok(v.clone()), None => no(format!("`{r}` does not exist")) }
    }
    fn node(&mut self, v: &Value) -> Res<usize> { self.depth += 1; if self.depth > 100 { return no("the schema is nested too deeply"); } if self.nodes.len() > 20000 { return no("the schema is too large"); } let r = self.node_(v); self.depth -= 1; r }
    fn node_(&mut self, v: &Value) -> Res<usize> {
        let o = match v { Value::Bool(true) => return Ok(ANY), Value::Object(o) => o, _ => return no("a schema has to be an object") };
        for k in UNSUPPORTED { if let Some(x) = o.get(k) { if !(k == "uniqueItems" && x == false) && !(k == "multipleOf" && x.as_f64() == Some(1.0) && o.get("type").map_or(false, |t| t == "integer")) { return no(format!("`{k}` is not supported")); } } }
        if o.get("nullable") == Some(&Value::Bool(true)) { let mut m = o.clone(); m.shift_remove("nullable"); let a = self.node(&Value::Object(m))?; return Ok(self.add(Node::Alt(vec![a, NULL]))); }
        if let Some(r) = o.get("$ref").and_then(Value::as_str) {
            let mut rest = o.clone(); rest.shift_remove("$ref"); rest.shift_remove("$defs"); rest.shift_remove("definitions");
            if constrains(&rest) { let t = self.resolve(r)?; let Value::Object(t) = t else { return no("a reference has to name an object") }; let m = merge(&rest, &t)?; return self.node(&Value::Object(m)); }
            if let Some(&i) = self.refs.get(r) { return Ok(i); }
            let t = self.resolve(r)?; let i = self.add(Node::Alt(vec![])); self.refs.insert(r.into(), i); let n = self.node(&t)?; self.nodes[i] = Node::Alt(vec![n]); return Ok(i);
        }
        if let Some(a) = o.get("allOf").and_then(Value::as_array) {
            let mut m = o.clone(); m.shift_remove("allOf");
            for x in a { let mut x = x.clone(); for _ in 0..32 { let Some(r) = x.get("$ref").and_then(Value::as_str).map(str::to_string) else { break }; let t = self.resolve(&r)?; let (Value::Object(a), Value::Object(b)) = (&x, &t) else { return no("`allOf` needs objects") }; let mut a = a.clone(); a.shift_remove("$ref"); x = Value::Object(merge(&a, b)?); } let Value::Object(x) = &x else { return no("`allOf` needs objects") }; m = merge(&m, x)?; }
            return self.node(&Value::Object(m));
        }
        if let Some(c) = o.get("const") { return Ok(self.add(Node::Lit(vec![c.to_string().into_bytes()]))); }
        if let Some(e) = o.get("enum") { let e = e.as_array().filter(|e| !e.is_empty()).ok_or("response_format: `enum` needs values")?; let l = e.iter().filter(|x| fits(x, o.get("type"))).map(|x| x.to_string().into_bytes()).collect::<Vec<_>>(); if l.is_empty() { return no("no value of `enum` has the given type"); } return Ok(self.add(Node::Lit(l))); }
        for k in ["anyOf", "oneOf"] { if let Some(a) = o.get(k) {
            let a = a.as_array().filter(|a| !a.is_empty()).ok_or(format!("response_format: `{k}` needs schemas"))?; let mut m = o.clone(); m.shift_remove(k); let sib = constrains(&m); let mut l = vec![];
            for x in a { l.push(if sib { let mut y = x.clone(); if let Some(r) = x.get("$ref").and_then(Value::as_str) { y = self.resolve(r)?; } let Value::Object(y) = &y else { return no(format!("`{k}` needs objects")) }; let j = merge(&m, y)?; self.node(&Value::Object(j))? } else { self.node(x)? }); }
            return Ok(self.add(Node::Alt(l)));
        } }
        let ty: Vec<String> = match o.get("type") {
            Some(Value::String(s)) => vec![s.clone()], Some(Value::Array(a)) if !a.is_empty() => a.iter().filter_map(Value::as_str).map(str::to_string).collect(), Some(_) => return no("`type` has to be a name or a list of names"),
            None => { let t: Vec<String> = TYPES.iter().filter(|(_, k)| k.iter().any(|k| o.contains_key(*k))).map(|(t, _)| t.to_string()).collect(); if t.is_empty() { return Ok(ANY); } t }   // the keywords tell the type
        };
        if ty.len() > 1 { let l = ty.iter().map(|t| self.typed(t, o)).collect::<Res<Vec<_>>>()?; return Ok(self.add(Node::Alt(l))); } self.typed(ty.first().ok_or("response_format: empty `type`")?, o)
    }
    fn typed(&mut self, t: &str, o: &Map<String, Value>) -> Res<usize> {
        let count = |k: &str, z: usize| -> Res<usize> { match o.get(k) { None | Some(Value::Null) => Ok(z), Some(x) => x.as_f64().filter(|x| *x >= 0.0 && x.fract() == 0.0).map(|x| x as usize).ok_or(format!("response_format: `{k}` has to be a count")) } };
        Ok(match t {
            "null" => NULL, "boolean" => self.add(Node::Alt(vec![TRUE, FALSE])),
            "string" => {
                let (min, max) = (count("minLength", 0)?, count("maxLength", usize::MAX)?); if min > max { return no("minLength is above maxLength"); }
                let dfa = match o.get("pattern").and_then(Value::as_str) {
                    Some(p) if min > 0 || max < usize::MAX => return no(format!("`pattern` ({p}) together with minLength or maxLength is not supported; put the length into the pattern")), Some(p) => Some(pattern(p)?),
                    None if min > 0 || max < usize::MAX => None, None => match o.get("format").and_then(Value::as_str).and_then(format) { Some(p) => Some(pattern(p)?), None => None },
                }; if dfa.is_none() && min == 0 && max == usize::MAX { STR } else { self.add(Node::Str { dfa, min, max }) }
            }
            "integer" | "number" => {
                let int = t == "integer"; let g = |k: &str| o.get(k).and_then(Value::as_f64); let units = |x: f64| -> i128 { if x.abs() >= 1e24 { if x > 0.0 { INF } else { -INF } } else { let i = x.trunc(); i as i128 * U + ((x - i) * U as f64).round() as i128 } };
                let (mut lo, mut hi, mut ex_lo, mut ex_hi) = (g("minimum").map_or(-INF, units), g("maximum").map_or(INF, units), o.get("exclusiveMinimum") == Some(&Value::Bool(true)), o.get("exclusiveMaximum") == Some(&Value::Bool(true)));
                if let Some(x) = g("exclusiveMinimum").map(units) { if x >= lo { lo = x; ex_lo = true; } } if let Some(x) = g("exclusiveMaximum").map(units) { if x <= hi { hi = x; ex_hi = true; } }
                if ex_lo && lo > -INF { lo += 1; } if ex_hi && hi < INF { hi -= 1; } if int { if lo > -INF { lo = -(-lo).div_euclid(U) * U; } if hi < INF { hi = hi.div_euclid(U) * U; } }
                if lo > hi { return no("the bounds of a number leave no value"); } let bound = lo > -INF || hi < INF; if !int && !bound { NUM } else { self.add(Node::Num { int, bound, lo, hi }) }
            }
            "array" => {
                let (min, max) = (count("minItems", 0)?, count("maxItems", usize::MAX)?); let mut prefix = vec![]; let mut rest = o.get("items").cloned();
                if let Some(Value::Array(a)) = &rest { for x in a { prefix.push(self.node(x)?); } rest = o.get("additionalItems").cloned(); } else if let Some(a) = o.get("prefixItems").and_then(Value::as_array) { for x in a { prefix.push(self.node(x)?); } }
                let item = match rest { Some(Value::Bool(false)) => None, None => Some(ANY), Some(x) => Some(self.node(&x)?) }; if min > max || (item.is_none() && min > prefix.len()) { return no("minItems cannot be reached"); }
                self.add(Node::Arr { prefix, item, min, max })
            }
            "object" => {
                let (min, max) = (count("minProperties", 0)?, count("maxProperties", usize::MAX)?); let empty = Map::new(); let p = match o.get("properties") { None | Some(Value::Null) => &empty, Some(Value::Object(p)) => p, _ => return no("`properties` has to be an object") };
                let req: Vec<&str> = o.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect(); let mut props = vec![];
                for (k, x) in p { let n = self.node(x)?; props.push((Value::String(k.clone()).to_string().into_bytes(), k.clone(), n, req.contains(&k.as_str()))); }
                // without a statement about other keys, an object with listed properties gets only these
                let extra = match o.get("additionalProperties") { Some(Value::Bool(false)) => None, Some(Value::Bool(true)) => Some(ANY), Some(x @ Value::Object(_)) => Some(self.node(x)?), _ => if p.is_empty() { Some(ANY) } else { None } };
                for k in &req { if !p.contains_key(*k) { let Some(e) = extra.or((!matches!(o.get("additionalProperties"), Some(Value::Bool(false)))).then_some(ANY)) else { return no(format!("`{k}` is required but not allowed")) }; props.push((Value::String(k.to_string()).to_string().into_bytes(), k.to_string(), e, true)); } }
                if (min > 0 || max < usize::MAX) && !props.is_empty() { return no("minProperties and maxProperties are only supported without `properties` and `required`"); } if min > max || (extra.is_none() && min > 0) { return no("minProperties cannot be reached"); }
                self.add(Node::Obj { props, extra, min, max })
            }
            t => return no(format!("unknown type `{t}`")),
        })
    }
    /// A schema whose required parts contain themselves has no finite answer.
    fn finite(&self, root: usize) -> Res<()> {
        let mut ok = vec![false; self.nodes.len()];
        loop {
            let mut more = false;
            for i in 0..ok.len() { if !ok[i] { ok[i] = match &self.nodes[i] { Node::Alt(a) => a.iter().any(|x| ok[*x]), Node::Obj { props, .. } => props.iter().all(|p| !p.3 || ok[p.2]), Node::Arr { prefix, item, min, .. } => (0..*min).take(prefix.len() + 1).all(|k| prefix.get(k).copied().or(*item).map_or(false, |x| ok[x])), _ => true }; more |= ok[i]; } }
            if !more { break; }
        }
        // parts that can never be finished must not be entered either
        // alternatives that lead back to themselves without writing anything
        let mut mark = vec![0u8; ok.len()];
        for i in 0..ok.len() { let mut q = vec![(i, false)]; while let Some((n, end)) = q.pop() { if end { mark[n] = 2; continue; } if mark[n] == 2 { continue; } if mark[n] == 1 { return no("a part of the schema refers to itself"); } let Node::Alt(a) = &self.nodes[n] else { mark[n] = 2; continue }; mark[n] = 1; q.push((n, true)); q.extend(a.iter().map(|x| (*x, false))); } }
        if !ok[root] { return no("the schema has no finite answer"); } if ok.iter().any(|x| !x) { return no("a part of the schema has no finite answer"); } Ok(())
    }
}
/// Whether a schema object says anything besides annotations.
fn constrains(o: &Map<String, Value>) -> bool { o.keys().any(|k| !matches!(k.as_str(), "title" | "description" | "default" | "examples" | "example" | "deprecated" | "readOnly" | "writeOnly" | "$schema" | "$id" | "$comment" | "$defs" | "definitions" | "discriminator" | "strict" | "name")) }
fn merge(a: &Map<String, Value>, b: &Map<String, Value>) -> Res<Map<String, Value>> {
    let mut m = a.clone();
    for (k, y) in b { match (m.get_mut(k), y) {
        (None, _) => { m.insert(k.clone(), y.clone()); }
        (Some(x), y) if x == y => {}
        (Some(Value::Object(x)), Value::Object(y)) if k == "properties" => for (n, s) in y { match x.get_mut(n) { None => { x.insert(n.clone(), s.clone()); } Some(o) if o == s => {} Some(o) => { let j = serde_json::json!({"allOf": [o.clone(), s.clone()]}); *o = j; } } },
        (Some(Value::Object(x)), Value::Object(y)) if k == "$defs" || k == "definitions" => for (n, s) in y { x.entry(n.clone()).or_insert_with(|| s.clone()); },
        (Some(Value::Array(x)), Value::Array(y)) if k == "required" => for s in y { if !x.contains(s) { x.push(s.clone()); } },
        (Some(Value::Array(x)), Value::Array(y)) if k == "enum" => x.retain(|s| y.contains(s)),
        (Some(x), y) if matches!(k.as_str(), "minimum" | "exclusiveMinimum" | "minLength" | "minItems") && y.is_number() => if y.as_f64() > x.as_f64() { *x = y.clone(); },
        (Some(x), y) if matches!(k.as_str(), "maximum" | "exclusiveMaximum" | "maxLength" | "maxItems") && y.is_number() => if y.as_f64() < x.as_f64() { *x = y.clone(); },
        (Some(x), y) if k == "additionalProperties" && (*x == false || *y == false) => *x = Value::Bool(false),
        (Some(x), y) if k == "type" && *x == "number" && *y == "integer" => *x = y.clone(),
        (Some(x), y) if k == "type" && *x == "integer" && *y == "number" => {}
        _ if !constrains(&Map::from_iter([(k.clone(), y.clone())])) => {}
        _ => return no(format!("cannot combine two different values of `{k}`")),
    } }
    Ok(m)
}
fn fits(v: &Value, t: Option<&Value>) -> bool {
    let one = |t: &str| match t { "string" => v.is_string(), "integer" => v.as_f64().map_or(false, |x| x.fract() == 0.0), "number" => v.is_number(), "boolean" => v.is_boolean(), "null" => v.is_null(), "object" => v.is_object(), "array" => v.is_array(), _ => false };
    match t { Some(Value::String(s)) => one(s), Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).any(one), _ => true }
}
fn format(f: &str) -> Option<&'static str> {
    Some(match f {
        "date" => r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|1\d|2[0-8])$|^\d{4}-(0[13-9]|1[0-2])-(29|30)$|^\d{4}-(0[13578]|1[02])-31$", "time" => r"^([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,6})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)?$",
        "date-time" => r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|1\d|2[0-8])T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,6})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)$|^\d{4}-(0[13-9]|1[0-2])-(29|30)T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,6})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)$|^\d{4}-(0[13578]|1[02])-31T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,6})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)$",
        "uuid" => r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$", "email" => r"^[A-Za-z0-9_%+-]+(\.[A-Za-z0-9_%+-]+)*@[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?)+$",
        "ipv4" => r"^((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$", _ => return None,   // an annotation, as the standard has it
    })
}
/// Turns a pattern (searched anywhere, ^ and $ at its ends) into an automaton over the whole string.
fn pattern(p: &str) -> Res<Dfa> {
    // alternatives at the top level carry their own anchors
    let (mut parts, mut cur, mut depth, mut class) = (vec![], String::new(), 0i32, false); let mut it = p.chars().peekable();
    while let Some(c) = it.next() { match c {
        '\\' => { let Some(n) = it.next() else { return no("a pattern ends with a backslash") }; match n { 'd' => cur.push_str("[0-9]"), 'w' => cur.push_str("[A-Za-z0-9_]"), 's' => cur.push_str("[ \\t\\r\\n\\x0b\\x0c]"), 'D' => cur.push_str("[^0-9]"), 'W' => cur.push_str("[^A-Za-z0-9_]"), 'S' => cur.push_str("[^ \\t\\r\\n\\x0b\\x0c]"), '/' => cur.push('/'), '-' if !class => cur.push('-'), n => { cur.push('\\'); cur.push(n); } } }
        '[' if !class => { class = true; cur.push(c); if it.peek() == Some(&'^') { cur.push(it.next().unwrap()); } }
        '[' => cur.push_str("\\["), ']' if class => { class = false; cur.push(c); } '&' | '~' if class => { cur.push('\\'); cur.push(c); }
        '(' if !class => { depth += 1; cur.push(c); } ')' if !class => { depth -= 1; cur.push(c); } '|' if !class && depth == 0 => parts.push(std::mem::take(&mut cur)), c => cur.push(c),
    } } parts.push(cur);
    let any = "(?s:.)*"; let l: Vec<String> = parts.iter().map(|q| { let (a, q) = q.strip_prefix('^').map_or((any, q.as_str()), |q| ("", q)); let esc = q.len() > 1 && q[..q.len() - 1].chars().rev().take_while(|c| *c == '\\').count() % 2 == 1; let (q, z) = if esc { (q, any) } else { q.strip_suffix('$').map_or((q, any), |q| (q, "")) }; format!("{a}(?:{q}){z}") }).collect(); let re = l.join("|");
    let err = |e: String| format!("response_format: pattern `{p}`: {e}"); let hir = regex_syntax::Parser::new().parse(&re).map_err(|e| err(e.to_string().lines().last().unwrap_or("").to_string()))?;
    if !hir.properties().look_set().is_empty() { return Err(err("anchors and word boundaries are only supported at its ends".into())); }
    let d = dense::Builder::new().syntax(syntax::Config::new()).configure(dense::Config::new().start_kind(StartKind::Anchored).match_kind(MatchKind::All).minimize(false).dfa_size_limit(Some(16 << 20)).determinize_size_limit(Some(32 << 20))).build(&re).map_err(|_| err("too large".into()))?;
    let s = d.start_state(&start::Config::new().anchored(Anchored::Yes)).map_err(|e| err(e.to_string()))?; 
    let mut from: HashMap<StateID, Vec<StateID>> = HashMap::from([(s, vec![])]); let (mut q, mut ends) = (vec![s], vec![]);
    while let Some(x) = q.pop() { if d.is_match_state(d.next_eoi_state(x)) { ends.push(x); } let mut last = x; for b in 0..=255 { let y = d.next_state(x, b); if y == last && b > 0 || d.is_dead_state(y) || d.is_quit_state(y) { continue; } last = y; from.entry(y).or_insert_with(|| { q.push(y); vec![] }).push(x); } }
    let mut live: HashSet<StateID> = ends.iter().copied().collect(); while let Some(x) = ends.pop() { for y in &from[&x] { if live.insert(*y) { ends.push(*y); } } }
    if !live.contains(&s) { return Err(err("matches nothing".into())); } Ok((d, s, live))
}

// ---- following an answer ----
#[derive(Clone, PartialEq, Debug)]
enum F {
    Val(usize),                                          // a value of this node comes next
    Colon,
    Lit { node: usize, alt: usize, pos: usize },
    Key { node: usize, prop: usize, pos: usize },
    Str { node: usize, n: usize, st: StateID, esc: u8, cp: u32, high: u32, more: u8, key: Option<(usize, String)> },   // esc: 1 after a backslash, 2-5 hex digits, 6 and 7 before the second half of a pair; key: further key of an object
    Num { node: usize, neg: bool, ph: u8, val: i128, dig: u8, dec: u8 },   // ph: 0 sign, 1 zero, 2 digits, 3 point, 4 fraction, 5 e, 6 its sign, 7 exponent
    Obj { node: usize, next: usize, n: usize, ph: u8 },  // ph: 0 after {, 1 after a value, 2 after a comma
    Arr { node: usize, n: usize, first: bool },
}
#[derive(Clone, PartialEq, Debug)]
struct St { f: Vec<F>, ws: u16, nl: u8 }
impl Schema {
    fn start(&self) -> Vec<St> { vec![St { f: vec![F::Val(self.root)], ws: 0, nl: 0 }] }
    fn run(&self, s: &[St], bytes: &[u8]) -> Vec<St> {
        let mut a: Vec<St> = vec![]; let mut o = vec![];
        for (i, b) in bytes.iter().enumerate() { for x in if i == 0 { s } else { &a[..] } { self.step(x.clone(), *b, &mut o); } a.clear(); for x in o.drain(..) { if !a.contains(&x) { a.push(x); } } if a.is_empty() { break; } }
        a
    }
    fn done(&self, s: &[St]) -> bool { s.iter().any(|x| match x.f.as_slice() { [] => true, [F::Num { .. }] => self.num_done(&x.f[0]), _ => false }) }
    fn num_done(&self, f: &F) -> bool { let F::Num { node, neg, ph, val, dec, .. } = f else { return false }; if !matches!(ph, 1 | 2 | 4 | 7) { return false; } let Node::Num { bound, lo, hi, .. } = &self.nodes[*node] else { return false }; if !bound { return true; } let v = val * 10i128.pow(12 - *dec as u32) * if *neg { -1 } else { 1 }; v >= *lo && v <= *hi }
    /// Whether a number that starts like this can end within its bounds.
    fn num_open(&self, f: &F) -> bool {
        let F::Num { node, neg, ph, val, dig, dec } = f else { return false }; let Node::Num { int, bound, lo, hi } = &self.nodes[*node] else { return false }; if !bound { return true; }
        let (lo, hi) = if *neg { (-hi, -lo) } else { (*lo, *hi) }; let hit = |a: i128, b: i128| a <= hi && b >= lo;   // bounds of the absolute value
        match ph { 0 => hi >= if *int { U } else { 0 }, 1 => hit(0, if *int { 0 } else { U - 1 }), 2 => (0..=24 - *dig as u32).any(|k| { let p = 10i128.pow(k); let e = if *int { ((val + 1) * p - 1).checked_mul(U) } else { ((val + 1) * p).checked_mul(U).map(|x| x - 1) }; hit((val * p).checked_mul(U).unwrap_or(INF), e.unwrap_or(INF)) }), _ => { let p = 10i128.pow(12 - *dec as u32); hit(val * p, (val + 1) * p - 1) } }
    }
    fn step(&self, mut s: St, b: u8, out: &mut Vec<St>) {
        let Some(top) = s.f.last().cloned() else { return };
        // white space between the parts, no more than an indented answer needs: a model that would rather write something else hides in it
        if matches!(b, b' ' | b'\n' | b'\r' | b'\t') && !matches!(top, F::Lit { .. } | F::Key { .. } | F::Str { .. } | F::Num { .. }) {
            let begun = s.f.len() > 1 || !matches!(top, F::Val(_)); match b { b'\n' if s.nl < if begun { 1 } else { 2 } => { s.nl += 1; s.ws = 0; } b' ' | b'\t' if begun && (s.ws as usize) < if s.nl > 0 { 8 * s.f.len() } else { 1 } => s.ws += 1, _ => return } out.push(s); return;
        }
        if !matches!(top, F::Lit { .. } | F::Key { .. } | F::Str { .. } | F::Num { .. }) { s.ws = 0; s.nl = 0; }
        let l = s.f.len() - 1;
        match top {
            F::Val(node) => {
                match &self.nodes[node] {
                    Node::Any => { let n = match b { b'"' => STR, b'{' => OBJ, b'[' => ARR, b't' => TRUE, b'f' => FALSE, b'n' => NULL, b'-' | b'0'..=b'9' => NUM, _ => return }; s.f[l] = F::Val(n); self.step(s, b, out); }
                    Node::Alt(a) => for n in a { let mut c = s.clone(); c.f[l] = F::Val(*n); self.step(c, b, out); },
                    Node::Str { dfa, .. } => if b == b'"' { s.f[l] = F::Str { node, n: 0, st: dfa.as_ref().map_or(StateID::ZERO, |d| d.1), esc: 0, cp: 0, high: 0, more: 0, key: None }; out.push(s); },
                    Node::Num { .. } => { let f = match b { b'-' => F::Num { node, neg: true, ph: 0, val: 0, dig: 0, dec: 0 }, b'0' => F::Num { node, neg: false, ph: 1, val: 0, dig: 1, dec: 0 }, b'1'..=b'9' => F::Num { node, neg: false, ph: 2, val: (b - b'0') as i128, dig: 1, dec: 0 }, _ => return }; if self.num_open(&f) { s.f[l] = f; out.push(s); } }
                    Node::Lit(a) => for (alt, t) in a.iter().enumerate() { if t.first() == Some(&b) { let mut c = s.clone(); if t.len() == 1 { c.f.pop(); } else { c.f[l] = F::Lit { node, alt, pos: 1 }; } out.push(c); } },
                    Node::Obj { .. } => if b == b'{' && s.f.len() < DEPTH { s.f[l] = F::Obj { node, next: 0, n: 0, ph: 0 }; out.push(s); },
                    Node::Arr { .. } => if b == b'[' && s.f.len() < DEPTH { s.f[l] = F::Arr { node, n: 0, first: true }; out.push(s); },
                }
            }
            F::Colon => if b == b':' { s.f.pop(); out.push(s); },
            F::Lit { node, alt, pos } => { let Node::Lit(a) = &self.nodes[node] else { return }; if a[alt].get(pos) == Some(&b) { if pos + 1 == a[alt].len() { s.f.pop(); } else { s.f[l] = F::Lit { node, alt, pos: pos + 1 }; } out.push(s); } }
            F::Key { node, prop, pos } => { let Node::Obj { props, .. } = &self.nodes[node] else { return }; let k = &props[prop].0; if k.get(pos) == Some(&b) { if pos + 1 == k.len() { s.f.pop(); } else { s.f[l] = F::Key { node, prop, pos: pos + 1 }; } out.push(s); } }
            F::Num { node, neg, ph, val, dig, dec } => {
                let Node::Num { int, bound, .. } = &self.nodes[node] else { return }; let d = b.wrapping_sub(b'0'); let v = |val: i128| if *bound { val * 10 + d as i128 } else { 0 }; let num = |ph, val, dig, dec| F::Num { node, neg, ph, val, dig, dec };
                let f = match (ph, b) {
                    (0, b'0') if !int => num(1, 0, 1, 0), (0, b'1'..=b'9') => num(2, d as i128, 1, 0), (2, b'0'..=b'9') if dig < 24 => num(2, v(val), dig + 1, 0),
                    (1 | 2, b'.') if !int => num(3, val, dig, 0), (3 | 4, b'0'..=b'9') if dec < 12 || (!bound && dec < 24) => num(4, v(val), dig, dec + 1),
                    (1 | 2 | 4, b'e' | b'E') if !int && !bound => num(5, 0, 0, 0), (5, b'+' | b'-') => num(6, 0, 0, 0), (5 | 6, b'0'..=b'9') => num(7, 0, 1, 0), (7, b'0'..=b'9') if dig < 2 => num(7, 0, dig + 1, 0),
                    _ => { if self.num_done(&s.f[l]) { s.f.pop(); self.step(s, b, out); } return; }   // the number has ended, the byte belongs to what surrounds it
                };
                if self.num_open(&f) { s.f[l] = f; out.push(s); }
            }
            F::Arr { node, n, first } => {
                let Node::Arr { prefix, item, min, max } = &self.nodes[node] else { return }; let next = if n < *max { prefix.get(n).copied().or(*item) } else { None };
                if b == b']' { if n >= *min { s.f.pop(); out.push(s); } } else if let Some(x) = next { s.f[l] = F::Arr { node, n: n + 1, first: false }; s.f.push(F::Val(x)); if first { self.step(s, b, out); } else if b == b',' { out.push(s); } }
            }
            F::Obj { node, next, n, ph } => {
                let Node::Obj { props, extra, min, max } = &self.nodes[node] else { return };
                match b {
                    b'}' if ph < 2 => if n >= *min && props[next..].iter().all(|p| !p.3) { s.f.pop(); out.push(s); },
                    b',' if ph == 1 => if n < *max && (next < props.len() || extra.is_some()) { s.f[l] = F::Obj { node, next, n, ph: 2 }; out.push(s); },
                    b'"' if ph != 1 && n < *max => {
                        for j in next..props.len() { let mut c = s.clone(); c.f[l] = F::Obj { node, next: j + 1, n: n + 1, ph: 1 }; c.f.extend([F::Val(props[j].2), F::Colon, F::Key { node, prop: j, pos: 1 }]); out.push(c); if props[j].3 { return; } }
                        if let Some(x) = extra { s.f[l] = F::Obj { node, next: props.len(), n: n + 1, ph: 1 }; s.f.extend([F::Val(*x), F::Colon, F::Str { node: STR, n: 0, st: StateID::ZERO, esc: 0, cp: 0, high: 0, more: 0, key: Some((node, String::new())) }]); out.push(s); }
                    }
                    _ => {}
                }
            }
            F::Str { node, n, st, esc, cp, high, more, key } => {
                let Node::Str { dfa, min, max } = &self.nodes[node] else { return }; let keep = |esc, cp, high, more| F::Str { node, n, st, esc, cp, high, more, key: key.clone() };
                let hex = |b: u8| (b as char).to_digit(16);
                // the pattern sees every byte as soon as it is written, so that nothing is begun that cannot end
                let feed = |st: StateID, x: &[u8]| match dfa { None => Some(st), Some((d, _, live)) => { let mut st = st; for x in x { st = d.next_state(st, *x); } live.contains(&st).then_some(st) } };
                let part = |st, cp, high, more| F::Str { node, n, st, esc: 0, cp, high, more, key: key.clone() };
                let raw = esc == 0 && (b >= 0x80 || more > 0); let st = if raw { let Some(x) = feed(st, &[b]) else { return }; x } else { st };
                let c = match (esc, more) {
                    (0, 0) => match b {
                        b'"' => { if n < *min || dfa.as_ref().map_or(false, |d| !d.0.is_match_state(d.0.next_eoi_state(st))) { return; } if let Some((o, k)) = &key { let Node::Obj { props, .. } = &self.nodes[*o] else { return }; if props.iter().any(|p| p.1 == *k) { return; } } s.f.pop(); out.push(s); return; }
                        _ if n >= *max => return, 0..=0x1f => return, b'\\' => { if [8u8, 9, 10, 12, 13, b'"', b'\\', b'/'].iter().any(|x| feed(st, &[*x]).is_some()) { s.f[l] = keep(1, 0, 0, 0); out.push(s); } return; } 0x20..=0x7f => b as u32,
                        0xc2..=0xdf => { s.f[l] = part(st, b as u32 & 31, 0, 1); out.push(s); return; } 0xe0..=0xef => { s.f[l] = part(st, b as u32 & 15, 0, 2); out.push(s); return; } 0xf0..=0xf4 => { s.f[l] = part(st, b as u32 & 7, 0, 3); out.push(s); return; } _ => return,
                    },
                    (0, m) => {
                        if !(0x80..=0xbf).contains(&b) { return; } let v = cp << 6 | (b as u32 & 63); if m == 2 && (v < 0x20 || (0x360..0x380).contains(&v)) && cp < 16 && high == 0 { return; } if m == 3 && !(0x10..=0x10f).contains(&v) { return; }
                        if m > 1 { s.f[l] = part(st, v, 1, m - 1); out.push(s); return; } v
                    }
                    (1, _) => match b { b'"' | b'\\' | b'/' => b as u32, b'b' => 8, b'f' => 12, b'n' => 10, b'r' => 13, b't' => 9, b'u' if dfa.is_none() => { s.f[l] = keep(2, 0, high, 0); out.push(s); return; } _ => return },
                    (2..=4, _) => { let Some(h) = hex(b) else { return }; let v = cp << 4 | h; let left = 12 - 4 * (esc as u32 - 2); let (a, z) = (v << left, (v << left) + (1 << left) - 1); if if high > 0 { z < 0xdc00 || a > 0xdfff } else { a >= 0xdc00 && z <= 0xdfff } { return; } s.f[l] = keep(esc + 1, v, high, 0); out.push(s); return; }
                    (5, _) => { let Some(h) = hex(b) else { return }; let v = cp << 4 | h; if high > 0 { if !(0xdc00..=0xdfff).contains(&v) { return; } 0x10000 + ((high - 0xd800) << 10) + (v - 0xdc00) } else if (0xd800..=0xdbff).contains(&v) { s.f[l] = keep(6, 0, v, 0); out.push(s); return; } else if (0xdc00..=0xdfff).contains(&v) { return; } else { v } }
                    (6, _) => { if b == b'\\' { s.f[l] = keep(7, 0, high, 0); out.push(s); } return; }
                    _ => { if b == b'u' { s.f[l] = keep(2, 0, high, 0); out.push(s); } return; }
                };
                let Some(c) = char::from_u32(c) else { return }; let st = if raw { st } else { let Some(x) = feed(st, c.encode_utf8(&mut [0; 4]).as_bytes()) else { return }; x };
                let key = key.map(|(o, mut k)| { k.push(c); (o, k) }); s.f[l] = F::Str { node, n: n + 1, st, esc: 0, cp: 0, high: 0, more: 0, key }; out.push(s);
            }
        }
    }
}

// ---- the choice of tokens ----
/// What the constraint needs to know about the vocabulary. `bytes` is empty for tokens that are not plain text.
pub struct Vocab { pub bytes: Vec<Vec<u8>>, single: [i32; 256], pub eos: Vec<i32>, pub think_end: i32, pub tool: i32 }
impl Vocab {
    pub fn new(bytes: Vec<Vec<u8>>, eos: Vec<i32>, think_end: i32, tool: i32) -> Self { let mut single = [-1; 256]; for (i, b) in bytes.iter().enumerate() { if b.len() == 1 && single[b[0] as usize] < 0 { single[b[0] as usize] = i as i32; } } Vocab { bytes, single, eos, think_end, tool } }
}
#[derive(PartialEq)] enum Mode { Think, Start, Json, Free }
pub struct Guide { s: Arc<Schema>, v: Arc<Vocab>, st: Vec<St>, mode: Mode, tools: bool }
impl Guide {
    /// `thinking`: the prompt has opened a block of thoughts, the JSON follows after its end. `tools`: a call may take the place of the answer.
    pub fn new(s: Arc<Schema>, v: Arc<Vocab>, thinking: bool, tools: bool) -> Self { let st = s.start(); Guide { s, v, st, mode: if thinking { Mode::Think } else { Mode::Start }, tools } }
    #[cfg(test)] fn valid(&self, t: i32) -> bool { self.allows(t, true) }
    /// `top`: the token is the model's first choice. Only then may a call begin, otherwise it would stand in for an answer the constraint forbids.
    pub fn allows(&self, t: i32, top: bool) -> bool {
        let eos = self.v.eos.contains(&t);
        match self.mode {
            Mode::Think => !eos, Mode::Free => true, Mode::Start if t >= 0 && self.tools && top && t == self.v.tool => true,
            _ => if eos { self.s.done(&self.st) } else { match self.v.bytes.get(t as usize) { Some(b) if !b.is_empty() => !self.s.run(&self.st, b).is_empty(), _ => false } },
        }
    }
    pub fn advance(&mut self, t: i32) {
        match self.mode {
            Mode::Think => if t == self.v.think_end { self.mode = Mode::Start; }, Mode::Free => {}
            Mode::Start if self.tools && t >= 0 && t == self.v.tool => self.mode = Mode::Free,
            _ => if !self.v.eos.contains(&t) { if let Some(b) = self.v.bytes.get(t as usize) { self.st = self.s.run(&self.st, b); if b.iter().any(|c| !c.is_ascii_whitespace()) { self.mode = Mode::Json; } } },
        }
    }
    /// A valid token for the case that none of the likely ones is.
    pub fn force(&self) -> i32 {
        let eos = self.v.eos.first().copied().unwrap_or(0); if self.mode == Mode::Think { return self.v.think_end; } if self.mode == Mode::Free || self.st.is_empty() || self.s.done(&self.st) { return eos; }
        let first = b"\"}]:,0123456789-tfn{[abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ. "; for b in first.iter().copied().chain(0..=255) { let t = self.v.single[b as usize]; if t >= 0 && !self.s.run(&self.st, &[b]).is_empty() { return t; } } eos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn ok(s: &Schema, t: &str) -> bool { let r = s.run(&s.start(), t.as_bytes()); s.done(&r) }
    fn check(schema: Value, good: &[&str], wrong: &[&str]) { let s = Schema::compile(&schema).unwrap_or_else(|e| panic!("{schema}: {e}")); for t in good { assert!(serde_json::from_str::<Value>(t).is_ok(), "{t}"); assert!(ok(&s, t), "{schema} should take {t}"); } for t in wrong { assert!(!ok(&s, t), "{schema} should not take {t}"); } }
    #[test] fn free() {
        let s = Schema::object();
        for t in [r#"{}"#, r#"{"a": [1, -2.5e+3, true, null, "x\n\u00e4\ud83d\ude00ü😀"], "b": {"c": {}}}"#, "\n\n{\n    \"a\": []\n}"] { assert!(serde_json::from_str::<Value>(t).is_ok()); assert!(ok(&s, t), "{t}"); }
        for t in ["[]", "{", r#"{"a"}"#, r#"{"a":1,}"#, r#"{"a":01}"#, r#"{"a":1.}"#, r#"{"a":"\x"}"#, r#"{"a":"\ud83d"}"#, r#"{"a":"\ude00"}"#, "{\"a\":\"\n\"}", r#"{"a":tru}"#, r#"{} x"#, "Here: {}", r#"{"a":+1}"#, "{\n\n}", " {}", "{  }", "{\r\n}"] { assert!(!ok(&s, t), "{t}"); }
        for b in [&[0xc0u8, 0x80][..], &[0xed, 0xa0, 0x80], &[0xf4, 0x90, 0x80, 0x80], &[0xe0, 0x80, 0x80], &[0xff], &[0xf0, 0x80, 0x80, 0x80]] { let mut t = b"{\"a\":\"".to_vec(); t.extend(b); t.extend(b"\"}"); assert!(s.run(&s.start(), &t).is_empty(), "{b:x?}"); }
        for c in ['\u{80}', '\u{7ff}', '\u{800}', '\u{d7ff}', '\u{e000}', '\u{ffff}', '\u{10000}', '\u{10ffff}', 'ä', '日', '😀'] { assert!(ok(&s, &format!("{{\"{c}\":\"{c}\"}}")), "{c:?}"); }
    }
    #[test] fn objects() {
        let p = json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tag": {"enum": ["a", "ab", 3, null]}}, "required": ["name", "tag"]});
        check(p, &[r#"{"name":"x","age":3,"tag":"ab"}"#, r#"{"name":"","tag":null}"#, r#"{ "name" : "x" , "tag" : 3 }"#], &[r#"{"name":"x"}"#, r#"{"name":"x","age":3.5,"tag":"a"}"#, r#"{"name":"x","tag":"b"}"#, r#"{"name":"x","tag":"a","z":1}"#, r#"{"name":"x","tag":"a",}"#, r#"{"tag":"a"}"#]);
        check(json!({"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": {"type": "string"}}), &[r#"{"b":"x"}"#, r#"{"a":1,"b":"x","aa":"y"}"#, "{}"], &[r#"{"a":"x"}"#, r#"{"b":1}"#, r#"{"b":"x","a":"y"}"#, r#"{"b":"x","\u0061":"y"}"#]);
        check(json!({"type": "object", "additionalProperties": {"type": "integer"}, "minProperties": 1, "maxProperties": 2}), &[r#"{"b":1}"#, r#"{"b":1,"c":2}"#], &["{}", r#"{"b":1,"c":2,"d":3}"#]);
        check(json!({"type": "object", "properties": {"ä\"b": {"type": "null"}}, "required": ["ä\"b"], "additionalProperties": false}), &[r#"{"ä\"b":null}"#], &["{}"]);
        check(json!({"type": "object", "required": ["x"]}), &[r#"{"x":[1]}"#, r#"{"x":1,"y":2}"#], &["{}", r#"{"y":2}"#]);
    }
    #[test] fn arrays() {
        check(json!({"type": "array", "items": {"type": "boolean"}, "minItems": 1, "maxItems": 2}), &["[true]", "[true, false]"], &["[]", "[true,true,true]", "[1]", "[true,]"]);
        check(json!({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": false, "minItems": 2}), &[r#"["a",1]"#], &[r#"["a"]"#, r#"["a",1,2]"#]);
        check(json!({"items": {"type": "array", "items": {"type": "number"}}}), &["[[1.5],[]]"], &["[1]"]);
    }
    #[test] fn numbers() {
        check(json!({"type": "integer", "minimum": 5, "maximum": 120}), &["5", "9", "10", "99", "120"], &["4", "0", "121", "1", "5.0", "-5", "05", "1200"]);
        check(json!({"type": "integer", "minimum": -20, "exclusiveMaximum": 0}), &["-1", "-20"], &["0", "-21", "1", "-"]);
        check(json!({"type": "number", "minimum": 0, "maximum": 1}), &["0", "1", "0.5", "1.0", "0.000001"], &["1.1", "2", "-0.1", "1e0"]);
        check(json!({"type": "number", "exclusiveMinimum": 0.5, "exclusiveMaximum": 0.7}), &["0.6", "0.51", "0.6999"], &["0.5", "0.7", "0.50", "0"]);
        check(json!({"type": "number"}), &["0", "-1.5E-7", "123456789012345678901"], &["-", "1e", ".5", "00"]);
        // no prefix that is accepted may be a dead end
        for (lo, hi) in [(3, 7), (0, 0), (95, 105), (-7, 1003), (1000, 1000), (-12, -11)] { let s = Schema::compile(&json!({"type": "integer", "minimum": lo, "maximum": hi})).unwrap(); let mut q = vec![(s.start(), String::new())]; let mut n = 0; while let Some((st, t)) = q.pop() { if s.done(&st) { n += 1; assert!((lo..=hi).contains(&t.parse::<i32>().unwrap()), "{t}"); } let mut any = false; for b in b'-'..=b'9' { let r = s.run(&st, &[b]); if !r.is_empty() { any = true; q.push((r, format!("{t}{}", b as char))); } } assert!(any || s.done(&st), "dead end {t}"); } assert_eq!(n, hi - lo + 1); }
    }
    #[test] fn strings() {
        check(json!({"type": "string", "minLength": 2, "maxLength": 3}), &[r#""ab""#, r#""äöü""#, r#""a\n""#, r#""\ud83d\ude00x""#], &[r#""a""#, r#""abcd""#, r#""\ud83d\ude00""#]);
        check(json!({"type": "string", "pattern": "^[A-Z]{2}\\d+$"}), &[r#""AB1""#, r#""AB123""#], &[r#""AB""#, r#""ab1""#, r#""AB1x""#]);
        check(json!({"type": "string", "pattern": "foo|^x$"}), &[r#""a foo b""#, r#""x""#], &[r#""xx""#, r#""fo""#]); check(json!({"type": "string", "pattern": "^[\\w.-]+/\\$$"}), &[r#""a.b-c/$""#], &[r#""a/""#]); check(json!({"type": "string", "pattern": "^[äß]\\n?.$"}), &[r#""äx""#, r#""ß\n😀""#], &[r#""öx""#, r#""ä\t\t""#]);
        let s = Schema::compile(&json!({"type": "string", "pattern": "^[a-zä]$"})).unwrap(); for t in [&b"\"\xe6"[..], b"\"\xc3\xb6", b"\"\\"] { assert!(s.run(&s.start(), t).is_empty()); }
        check(json!({"type": "string", "format": "date"}), &[r#""2026-12-25""#, r#""2026-01-31""#], &[r#""2026-13-01""#, r#""2026-02-30""#, r#""25.12.2026""#]);
        check(json!({"type": "string", "format": "date-time"}), &[r#""2026-12-25T08:00:00Z""#, r#""2026-12-25T08:00:00.123+01:00""#], &[r#""2026-12-25""#, r#""2026-12-25 08:00:00Z""#]); check(json!({"type": "string", "format": "uuid"}), &[r#""123e4567-e89b-12d3-a456-426614174000""#], &[r#""123""#]);
        check(json!({"type": "string", "format": "email"}), &[r#""a.b@example.org""#], &[r#""a@b""#, r#""a.@b.de""#]); check(json!({"type": "string", "format": "unknown"}), &[r#""x""#], &[]);
    }
    #[test] fn combined() {
        let tree = json!({"$defs": {"N": {"type": "object", "properties": {"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/N"}}}, "required": ["v", "kids"]}}, "$ref": "#/$defs/N"});
        check(tree, &[r#"{"v":1,"kids":[{"v":2,"kids":[]}]}"#], &[r#"{"v":1,"kids":[{"v":2}]}"#]);
        check(json!({"anyOf": [{"type": "integer"}, {"type": "null"}, {"type": "object", "properties": {"k": {"const": "a"}}, "required": ["k"]}, {"type": "object", "properties": {"k": {"const": "ab"}, "z": {"type": "boolean"}}, "required": ["k", "z"]}]}), &["1", "null", r#"{"k":"a"}"#, r#"{"k":"ab","z":true}"#], &[r#"{"k":"ab"}"#, r#"{"k":"a","z":true}"#, "1.5"]);
        check(json!({"type": ["string", "null"]}), &[r#""a""#, "null"], &["1"]); check(json!({"type": "integer", "nullable": true, "title": "x"}), &["1", "null"], &["true"]);
        check(json!({"$defs": {"C": {"enum": ["r", "g"]}}, "type": "object", "properties": {"c": {"$ref": "#/$defs/C", "description": "colour", "default": "r"}, "d": {"allOf": [{"$ref": "#/$defs/C"}], "title": "D"}}, "required": ["c", "d"]}), &[r#"{"c":"r","d":"g"}"#], &[r#"{"c":"b","d":"g"}"#, r#"{"c":"r","d":1}"#]);
        check(json!({"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"properties": {"b": {"type": "string"}}, "required": ["b"]}]}), &[r#"{"a":1,"b":"x"}"#], &[r#"{"a":1}"#, r#"{"b":"x"}"#]); check(json!({}), &["1", "[]"], &["x"]); check(json!({"const": {"a": 1}}), &[r#"{"a":1}"#], &["{}"]);
    }
    #[test] fn refused() {
        assert!(Schema::compile(&json!({"$defs": {"A": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "integer"}]}}, "$ref": "#/$defs/A"})).is_err());
        for s in [json!({"type": "array", "uniqueItems": true}), json!({"not": {}}), json!({"type": "integer", "multipleOf": 5}), json!({"$ref": "#/$defs/x"}), json!({"$ref": "http://x/y"}), json!({"type": "string", "pattern": "(?=a)b"}), json!({"type": "string", "pattern": "a$b"}), json!({"type": "string", "pattern": "("}), json!({"type": "strin"}), json!({"type": "integer", "minimum": 3, "maximum": 2}), json!(false), json!({"$defs": {"A": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "required": ["a"]}}, "$ref": "#/$defs/A"}), json!({"type": "string", "pattern": "a", "maxLength": 3})] { assert!(Schema::compile(&s).is_err(), "{s}"); }
        assert!(Schema::compile(&json!({"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"})).is_err());
    }
    fn vocab() -> Arc<Vocab> { let mut b: Vec<Vec<u8>> = (0..=255u8).map(|x| vec![x]).collect(); for t in ["{\"", "\": \"", "\"}", "Here", "\n\n", " {\""] { b.push(t.into()); } while b.len() < 270 { b.push(vec![]); } Arc::new(Vocab::new(b, vec![269], 268, 267)) }
    #[test] fn tokens() {
        let mut g = Guide::new(Schema::object(), vocab(), true, true); assert!(g.valid(b'x' as i32) && !g.valid(269)); assert_eq!(g.force(), 268); g.advance(268);
        assert!(g.allows(256, false) && g.allows(267, true) && !g.allows(267, false)); assert!(!g.valid(259) && g.valid(260) && g.valid(256) && g.valid(267) && !g.valid(269) && !g.valid(268)); g.advance(260); assert!(g.valid(267)); g.advance(256); assert!(!g.valid(267)); g.advance(b'a' as i32); g.advance(257); g.advance(b'x' as i32); assert!(g.valid(258) && !g.valid(269)); g.advance(258); assert!(g.valid(269) && !g.valid(260)); assert_eq!(g.force(), 269);
        let mut g = Guide::new(Schema::object(), vocab(), false, true); g.advance(267); assert!(g.valid(259) && g.valid(269));
    }
    /// Whatever is drawn, the answer ends as valid JSON of the schema.
    #[test] fn any_choice_ends_well() {
        let s = json!({"type": "object", "properties": {"id": {"type": "string", "pattern": "^[a-f]{3}\\d{2}$"}, "n": {"type": "integer", "minimum": 17, "maximum": 4321}, "x": {"type": "number", "minimum": -0.25, "maximum": 0.125}, "when": {"type": "string", "format": "date-time"}, "l": {"type": "array", "items": {"anyOf": [{"type": "string", "maxLength": 4}, {"type": "null"}]}, "minItems": 2, "maxItems": 5}, "c": {"enum": ["rot", "rosa", "blau"]}}, "required": ["id", "n", "x", "when", "l", "c"]});
        let c = Schema::compile(&s).unwrap(); let v = vocab(); let mut r = 1u64; let mut rnd = move |n: usize| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r % n as u64) as usize };
        for _ in 0..300 {
            let mut g = Guide::new(c.clone(), v.clone(), false, false); let mut t = vec![]; let mut end = false;
            for _ in 0..600 { let mut k = -1; for _ in 0..4 { let x = rnd(270) as i32; if g.valid(x) { k = x; break; } } if k < 0 { k = g.force(); assert!(g.valid(k), "{}", String::from_utf8_lossy(&t)); } if k == 269 { end = true; break; } t.extend(&v.bytes[k as usize]); g.advance(k); }
            assert!(end, "no end: {}", String::from_utf8_lossy(&t)); let j: Value = serde_json::from_slice(&t).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&t))); let n = j["n"].as_i64().unwrap(); let x = j["x"].as_f64().unwrap(); assert!((17..=4321).contains(&n) && (-0.25..=0.125).contains(&x) && j["id"].as_str().unwrap().len() == 5 && (2..=5).contains(&j["l"].as_array().unwrap().len()), "{j}");
        }
    }
}
