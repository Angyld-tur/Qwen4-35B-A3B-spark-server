//! Streaming parser for model output: reasoning, text and tool calls, written in XML (`<tool_call><function=..><parameter=..>`).
use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Debug, PartialEq, Clone)]
pub enum Out { Reasoning(String), Content(String), ToolStart { index: usize, name: String }, ToolArgs { index: usize, delta: String } }
#[derive(PartialEq, Clone, Copy, Debug)] enum St { Think, Text, Func, Param, After }

pub struct Parser { st: St, buf: String, tools: HashMap<String, Map<String, Value>>, on: bool, pub calls: usize, name: String, key: String, nparam: usize, stream_str: bool, val: String, started: bool, emitted_text: bool }

const TC: &str = "<tool_call>"; const FN: &str = "<function="; const PE: &str = "</parameter>"; const TE: &str = "</think>";
/// Length of the longest suffix of `s` that is a proper prefix of `pat`.
fn partial(s: &str, pat: &str) -> usize { (1..pat.len()).rev().find(|&n| n <= s.len() && s.is_char_boundary(s.len() - n) && pat.as_bytes().starts_with(&s.as_bytes()[s.len() - n..])).unwrap_or(0) }
fn esc(s: &str) -> String { let q = serde_json::to_string(s).unwrap(); q[1..q.len() - 1].to_string() }

impl Parser {
    /// `prefix`: text already forced into the prompt that belongs to the output (tool_choice = required / named).
    pub fn new(thinking: bool, tools: Option<&Vec<Value>>, prefix: &str) -> Self {
        let mut m = HashMap::new();
        for t in tools.into_iter().flatten() { let f = t.get("function").unwrap_or(t); if let Some(n) = f.get("name").and_then(Value::as_str) { m.insert(n.to_string(), f.pointer("/parameters/properties").and_then(Value::as_object).cloned().unwrap_or_default()); } }
        Parser { st: if thinking { St::Think } else { St::Text }, buf: prefix.to_string(), on: !m.is_empty(), tools: m, calls: 0, name: String::new(), key: String::new(), nparam: 0, stream_str: false, val: String::new(), started: false, emitted_text: false }
    }
    pub fn push(&mut self, s: &str, out: &mut Vec<Out>) { self.buf.push_str(s); while self.step(out, false) {} }
    /// `cut`: the answer hit the token limit. An unfinished tool call then keeps its incomplete JSON, so that no client
    /// executes a truncated write; after a regular stop a missing closing tag is repaired.
    pub fn finish(&mut self, cut: bool, out: &mut Vec<Out>) {
        while self.step(out, true) {}
        match self.st {
            St::Think | St::Text => { let b = std::mem::take(&mut self.buf); self.text(b, out); }
            St::Param if cut => { let b = std::mem::take(&mut self.buf); self.param_text(&b, out); }
            St::Func if cut => {}
            St::Param => { let b = std::mem::take(&mut self.buf); self.param_text(b.trim_end_matches('\n'), out); self.param_end(out); self.close(out); }
            St::Func => self.close(out),
            _ => {}
        }
    }
    fn text(&mut self, s: String, out: &mut Vec<Out>) {
        if s.is_empty() { return; }
        if self.st == St::Think { let s = if self.started { s } else { s.trim_start_matches('\n').to_string() }; if !s.is_empty() { self.started = true; out.push(Out::Reasoning(s)); } }
        else { let s = if self.emitted_text { s } else { s.trim_start_matches('\n').to_string() }; if !s.is_empty() { self.emitted_text = true; out.push(Out::Content(s)); } }
    }
    fn close(&mut self, out: &mut Vec<Out>) { out.push(Out::ToolArgs { index: self.calls - 1, delta: if self.nparam == 0 { "{}".into() } else { "}".into() } }); self.st = St::After; }
    fn param_text(&mut self, s: &str, out: &mut Vec<Out>) { if s.is_empty() { return; } if self.stream_str { out.push(Out::ToolArgs { index: self.calls - 1, delta: esc(s) }); } else { self.val.push_str(s); } }
    fn param_end(&mut self, out: &mut Vec<Out>) {
        let d = if self.stream_str { "\"".to_string() } else {
            let v = std::mem::take(&mut self.val); let v = v.trim();
            match serde_json::from_str::<Value>(v) { Ok(x) => x.to_string(), Err(_) => match v { "True" | "true" => "true".into(), "False" | "false" => "false".into(), "None" => "null".into(), _ => serde_json::to_string(v).unwrap() } }
        };
        out.push(Out::ToolArgs { index: self.calls - 1, delta: d }); self.nparam += 1; self.st = St::Func;
    }
    fn is_str(&self) -> bool {
        let Some(s) = self.tools.get(&self.name).and_then(|t| t.get(&self.key)) else { return true };
        let ty = |v: &Value| match v { Value::String(s) => s == "string", Value::Array(a) => a.iter().all(|x| x == "string"), _ => false };
        if let Some(t) = s.get("type") { return ty(t); }
        if let Some(e) = s.get("enum").and_then(Value::as_array) { return e.iter().all(Value::is_string); }
        if let Some(a) = s.get("anyOf").or(s.get("oneOf")).and_then(Value::as_array) { return a.iter().all(|x| x.get("type").map_or(false, ty)); }
        !s.as_object().map_or(false, |o| o.contains_key("properties") || o.contains_key("items") || o.contains_key("$ref"))
    }
    fn step(&mut self, out: &mut Vec<Out>, end: bool) -> bool {
        match self.st {
            St::Think | St::Text => {
                let think = self.st == St::Think;
                let te = if think { self.buf.find(TE) } else { None };
                // a call without the wrapper, or inside an unclosed reasoning block, still counts when it starts a line
                let line = |i: usize, b: &str| i == 0 || b[..i].ends_with('\n') || !think;
                let tc = if self.on { [self.buf.find(TC), self.buf.find(FN)].into_iter().flatten().filter(|&i| line(i, &self.buf)).min() } else { None };
                if let Some(i) = te { if tc.map_or(true, |t| i < t) { let r = self.buf.split_off(i); let t = std::mem::replace(&mut self.buf, r[TE.len()..].to_string()); let t = t.trim_end_matches('\n').to_string(); self.text(t, out); self.st = St::Text; return true; } }
                if let Some(i) = tc {
                    let r = &self.buf[i..];
                    let Some(f) = r.find(FN) else { if r.len() > 64 && !end { let b = std::mem::take(&mut self.buf); self.text(b, out); return false; } return self.hold(i, out); };
                    let Some(g) = r[f..].find('>') else { return self.hold(i, out); };
                    let name = r[f + FN.len()..f + g].trim().to_string(); let rest = r[f + g + 1..].to_string(); let head = self.buf[..i].trim_end().to_string(); self.text(head, out);
                    self.buf = rest; self.name = name.clone(); self.nparam = 0; out.push(Out::ToolStart { index: self.calls, name }); self.calls += 1; self.st = St::Func; return true;
                }
                let mut keep = 0; if think { keep = partial(&self.buf, TE); } if self.on { keep = keep.max(partial(&self.buf, TC)).max(partial(&self.buf, FN)); }
                // trailing newlines may precede </think> or a call; release them only when text follows
                let body = self.buf.len() - keep; let trail = if think || self.on { body - self.buf[..body].trim_end_matches('\n').len() } else { 0 };
                let r = self.buf.split_off(body - trail); let t = std::mem::replace(&mut self.buf, r); self.text(t, out); false
            }
            St::Func => {
                let b = self.buf.trim_start(); 
                if let Some(r) = b.strip_prefix("<parameter=") {
                    let Some(g) = r.find('>') else { return false }; let key = r[..g].trim().to_string(); let mut rest = &r[g + 1..]; if rest.is_empty() && !end { return false; } rest = rest.strip_prefix('\n').unwrap_or(rest); let rest = rest.to_string();
                    self.key = key; self.stream_str = self.is_str(); self.val.clear(); let d = format!("{}{}: {}", if self.nparam == 0 { "{" } else { ", " }, serde_json::to_string(&self.key).unwrap(), if self.stream_str { "\"" } else { "" });
                    out.push(Out::ToolArgs { index: self.calls - 1, delta: d }); self.buf = rest; self.st = St::Param; return true;
                }
                if let Some(r) = b.strip_prefix("</function>") { self.buf = r.to_string(); self.close(out); return true; }
                if let Some(r) = b.strip_prefix("</tool_call>") { self.buf = r.to_string(); self.close(out); self.st = St::Text; return true; }
                if b.len() > 24 { let nl = b.find('<').filter(|&i| i > 0); if let Some(i) = nl { self.buf = b[i..].to_string(); return true; } if !b.starts_with('<') { self.buf.clear(); } else { self.buf = b[1..].to_string(); return true; } }
                false
            }
            St::Param => {
                // the value ends at </parameter>; tolerate a missing one before the next parameter or the end of the call
                let e = [self.buf.find(PE), self.buf.find("\n<parameter="), self.buf.find("\n</function>")].into_iter().flatten().min();
                if let Some(i) = e {
                    let closed = self.buf[i..].starts_with(PE); let r = self.buf[i + if closed { PE.len() } else { 1 }..].to_string(); let v = self.buf[..i].strip_suffix('\n').unwrap_or(&self.buf[..i]).to_string();
                    self.param_text(&v, out); self.buf = r; self.param_end(out); return true;
                }
                let k = ["\n</parameter>", "\n<parameter=", "\n</function>", PE].iter().map(|p| partial(&self.buf, p)).max().unwrap(); let r = self.buf.split_off(self.buf.len() - k); let t = std::mem::replace(&mut self.buf, r); self.param_text(&t, out); false
            }
            St::After => {
                let b = self.buf.trim_start(); if let Some(r) = b.strip_prefix("</tool_call>") { self.buf = r.to_string(); self.st = St::Text; return true; }
                if b.is_empty() || (!end && "</tool_call>".starts_with(b)) { return false; } self.buf = b.to_string(); self.st = St::Text; true
            }
        }
    }
    fn hold(&mut self, i: usize, out: &mut Vec<Out>) -> bool { let r = self.buf.split_off(i); let t = std::mem::replace(&mut self.buf, r); if !t.trim_end().is_empty() { let t = t.trim_end().to_string(); self.text(t, out); } false }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(think: bool, s: &str, step: usize) -> (String, String, Vec<(String, String)>) {
        let tools: Vec<Value> = serde_json::from_str(r#"[{"type":"function","function":{"name":"edit","parameters":{"properties":{"path":{"type":"string"},"n":{"type":"integer"},"all":{"type":"boolean"},"edits":{"type":"array"}}}}},{"type":"function","function":{"name":"ls","parameters":{}}}]"#).unwrap();
        let mut p = Parser::new(think, Some(&tools), ""); let mut o = vec![]; let c: Vec<char> = s.chars().collect(); for x in c.chunks(step) { p.push(&x.iter().collect::<String>(), &mut o); } p.finish(false, &mut o);
        let (mut r, mut t, mut k) = (String::new(), String::new(), vec![]); for x in o { match x { Out::Reasoning(s) => r += &s, Out::Content(s) => t += &s, Out::ToolStart { name, index } => { assert_eq!(index, k.len()); k.push((name, String::new())) } Out::ToolArgs { index, delta } => { k[index].1 += &delta } } } (r, t, k)
    }
    fn all(think: bool, s: &str) -> (String, String, Vec<(String, String)>) { let a = run(think, s, 1); for n in [2, 3, 7, 1000] { assert_eq!(a, run(think, s, n), "chunk size {n}"); } for (_, j) in &a.2 { serde_json::from_str::<Value>(j).expect(j); } a }
    #[test] fn reasoning_then_call() {
        let (r, t, k) = all(true, "Let me look.\n\n</think>\n\nOk.\n\n<tool_call>\n<function=edit>\n<parameter=path>\n/a \"b\".rs\nx\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=all>\nTrue\n</parameter>\n<parameter=edits>\n[{\"a\": 1}]\n</parameter>\n</function>\n</tool_call>");
        assert_eq!((r.as_str(), t.as_str()), ("Let me look.", "Ok.")); assert_eq!(k[0].0, "edit"); assert_eq!(serde_json::from_str::<Value>(&k[0].1).unwrap(), serde_json::json!({"path":"/a \"b\".rs\nx","n":3,"all":true,"edits":[{"a":1}]}));
    }
    #[test] fn two_calls_and_no_args() { let (_, t, k) = all(false, "<tool_call>\n<function=ls>\n</function>\n</tool_call>\n<tool_call>\n<function=edit>\n<parameter=path>\nq\n</parameter>\n</function>\n</tool_call>"); assert_eq!(t, ""); assert_eq!(k.len(), 2); assert_eq!(k[0].1, "{}"); }
    #[test] fn call_inside_open_reasoning() { let (r, _, k) = all(true, "I will list.\n<tool_call>\n<function=ls>\n</function>\n</tool_call>"); assert_eq!(r, "I will list."); assert_eq!(k.len(), 1); }
    #[test] fn missing_wrapper() { let (_, t, k) = all(false, "Sure.\n<function=edit>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"); assert_eq!(t, "Sure."); assert_eq!(k.len(), 1); }
    #[test] fn truncated_call() { let (_, _, k) = all(false, "<tool_call>\n<function=edit>\n<parameter=path>\nabc"); assert_eq!(k[0].1, "{\"path\": \"abc\"}"); }
    #[test] fn token_limit_keeps_call_incomplete() {
        let tools: Vec<Value> = serde_json::from_str(r#"[{"type":"function","function":{"name":"write","parameters":{"properties":{"content":{"type":"string"}}}}}]"#).unwrap();
        for s in ["<tool_call>\n<function=write>\n<parameter=content>\nabc", "<tool_call>\n<function=write>\n<parameter=content>\nabc\n</parameter>\n"] {
            let mut p = Parser::new(false, Some(&tools), ""); let mut o = vec![]; p.push(s, &mut o); p.finish(true, &mut o);
            let a: String = o.into_iter().filter_map(|x| if let Out::ToolArgs { delta, .. } = x { Some(delta) } else { None }).collect(); assert!(a.contains("abc")); assert!(serde_json::from_str::<Value>(&a).is_err(), "{a}");
        }
    }
    #[test] fn missing_parameter_end() { let (_, _, k) = all(false, "<tool_call>\n<function=edit>\n<parameter=path>\nabc\n<parameter=n>\n4\n</parameter>\n</function>\n</tool_call>"); assert_eq!(serde_json::from_str::<Value>(&k[0].1).unwrap(), serde_json::json!({"path":"abc","n":4})); }
    #[test] fn plain_text_keeps_newlines() { let (_, t, k) = all(false, "a < b\n\nfoo <tool> bar\n"); assert_eq!(t, "a < b\n\nfoo <tool> bar\n"); assert!(k.is_empty()); }
    #[test] fn empty_think() { let (r, t, _) = all(true, "\n</think>\n\nHi"); assert_eq!((r.as_str(), t.as_str()), ("", "Hi")); }
}
