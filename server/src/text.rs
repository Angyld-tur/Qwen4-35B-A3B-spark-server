//! Chat template rendering, segment-cached tokenisation and byte-exact incremental detokenisation.
use minijinja::{value::Value as JV, Environment, Error, ErrorKind};
use serde_json::Value;
use std::{collections::HashMap, sync::Mutex};

/// json.dumps(x, ensure_ascii=False) as the reference template environment prints it.
pub fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => { out.push('['); for (i, x) in a.iter().enumerate() { if i > 0 { out.push_str(", "); } py_json(x, out); } out.push(']'); }
        Value::Object(o) => { out.push('{'); for (i, (k, x)) in o.iter().enumerate() { if i > 0 { out.push_str(", "); } out.push_str(&serde_json::to_string(k).unwrap()); out.push_str(": "); py_json(x, out); } out.push('}'); }
        x => out.push_str(&serde_json::to_string(x).unwrap()),
    }
}
pub struct Text {
    env: Environment<'static>, tk: tokenizers::Tokenizer, bytes: Vec<Option<Vec<u8>>>, special: Vec<bool>, plain: Vec<bool>,
    starts: Vec<(String, i32)>, cache: Mutex<HashMap<Box<str>, (Box<[i32]>, u64)>>, tick: std::sync::atomic::AtomicU64, pub think_end: i32,
}
impl Text {
    pub fn load(dir: &str, template: Option<&str>) -> Result<Self, String> {
        let src = match template { Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?, None => std::fs::read_to_string(format!("{dir}/chat_template.jinja")).map_err(|e| format!("chat template: {e}"))? };
        let mut env = Environment::new();
        env.set_trim_blocks(true); env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |m: String| -> Result<JV, Error> { Err(Error::new(ErrorKind::InvalidOperation, m)) });
        env.add_filter("tojson", |v: JV| -> Result<JV, Error> { let j = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?; let mut s = String::new(); py_json(&j, &mut s); Ok(JV::from_safe_string(s)) });
        // `generation` blocks only mark assistant text for training masks; rendering ignores them
        let src = ["", "-"].iter().fold(src, |s, d| s.replace(&format!("{{%{d} generation"), &format!("{{%{d} if true")).replace(&format!("{{%{d} endgeneration"), &format!("{{%{d} endif")));
        env.add_template_owned("chat", src).map_err(|e| format!("chat template: {e:#}"))?;
        let mut tk = tokenizers::Tokenizer::from_file(format!("{dir}/tokenizer.json")).map_err(|e| e.to_string())?;
        // some checkpoints ship a truncation limit that would silently cut long messages
        tk.with_truncation(None).map_err(|e| e.to_string())?; tk.with_padding(None);
        // GPT-2 byte alphabet: printable characters stand for themselves, the rest is shifted to U+0100..
        let mut m = HashMap::new(); let mut n = 0u32;
        for b in 0u32..256 { let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b); let c = if keep { b } else { n += 1; 255 + n }; m.insert(char::from_u32(c).unwrap(), b as u8); }
        let added = tk.get_added_tokens_decoder(); let nv = tk.get_vocab_size(true).max(added.keys().max().map_or(0, |x| *x as usize + 1));
        let (mut bytes, mut special, mut plain) = (vec![None; nv], vec![false; nv], vec![false; nv]);
        for i in 0..nv as u32 {
            if let Some(a) = added.get(&i) { bytes[i as usize] = Some(a.content.clone().into_bytes()); special[i as usize] = a.special && !matches!(a.content.as_str(), "<think>" | "</think>" | "<tool_call>" | "</tool_call>"); }
            else if let Some(t) = tk.id_to_token(i) { bytes[i as usize] = Some(t.chars().filter_map(|c| m.get(&c).copied()).collect()); plain[i as usize] = true; }
        }
        let id = |s: &str| tk.token_to_id(s).map_or(-1, |x| x as i32);
        let think_end = id("</think>");
        // tokens that open a message; text before and after them tokenises independently
        let starts = vec![("<|im_start|>".to_string(), id("<|im_start|>"))];
        Ok(Text { env, tk, bytes, special, plain, starts, cache: Mutex::new(HashMap::new()), tick: Default::default(), think_end })
    }
    pub fn token_id(&self, s: &str) -> Option<i32> { self.tk.token_to_id(s).map(|x| x as i32) }
    pub fn render(&self, ctx: &Value) -> Result<String, String> {
        self.env.get_template("chat").unwrap().render(JV::from_serialize(ctx)).map_err(|e| e.detail().map(str::to_string).unwrap_or_else(|| format!("{e:#}")))
    }
    fn encode_raw(&self, s: &str) -> Vec<i32> { self.tk.encode(s, false).map(|e| e.get_ids().iter().map(|x| *x as i32).collect()).unwrap_or_default() }
    /// Special tokens split the text before pre-tokenisation, so messages tokenise independently and are cached.
    pub fn encode(&self, s: &str) -> Vec<i32> {
        use std::sync::atomic::Ordering::Relaxed;
        let now = self.tick.fetch_add(1, Relaxed); let mut out = Vec::with_capacity(s.len() / 3); let mut rest = s;
        while !rest.is_empty() {
            let first = rest.chars().next().map_or(0, char::len_utf8); let cut = self.starts.iter().filter_map(|(m, _)| rest[first..].find(m.as_str())).min().map_or(rest.len(), |i| i + first);
            let (seg, r) = rest.split_at(cut); rest = r;
            if seg.len() < 64 { out.extend(self.encode_raw(seg)); continue; }
            if let Some(e) = self.cache.lock().unwrap().get_mut(seg) { e.1 = now; out.extend_from_slice(&e.0); continue; }
            let ids = self.encode_raw(seg); out.extend_from_slice(&ids);
            let mut c = self.cache.lock().unwrap(); c.insert(seg.into(), (ids.into(), now));
            if c.len() > 20000 { let mut t: Vec<u64> = c.values().map(|x| x.1).collect(); t.sort_unstable(); let lim = t[t.len() / 4]; c.retain(|_, x| x.1 > lim); }
        }
        out
    }
    /// Positions worth a state snapshot: after the system prompt, after the last real user query, before the answer (the next prompt
    /// may render it differently), and roughly every 8k tokens.
    pub fn hints(&self, t: &[i32], last_query_end: Option<usize>) -> Vec<i32> {
        let starts: Vec<usize> = t.iter().enumerate().filter(|(i, x)| *i > 0 && self.starts.iter().any(|(_, m)| m == *x)).map(|(i, _)| i).collect(); let mut h = vec![];
        if let Some(&f) = starts.first() { h.push(f as i32); }
        if let Some(k) = last_query_end { if k > 0 && k <= starts.len() { h.push(starts[k - 1] as i32); } }
        if let Some(&s) = starts.last() { if s + 64 >= t.len() { h.push(s as i32); } }
        let mut next = 8192; for &s in &starts { if s >= next { h.push(s as i32); next = s + 8192; } }
        // a single long message gets restart points of its own
        let mut b: Vec<i32> = h.clone(); b.push(0); b.push(t.len() as i32); b.sort();
        for w in b.windows(2) { let mut p = w[0] + 16384; while p + 8192 <= w[1] { h.push(p); p += 16384; } }
        h.sort_unstable(); h.dedup(); h
    }
    /// The vocabulary as the JSON constraint sees it: tokens with a meaning of their own do not count as text.
    pub fn vocab(&self, eos: Vec<i32>) -> crate::json::Vocab {
        let b = self.bytes.iter().zip(&self.plain).map(|(b, p)| if *p { b.clone().unwrap_or_default() } else { vec![] }).collect(); let id = |s: &str| self.token_id(s).unwrap_or(-1);
        crate::json::Vocab::new(b, eos, self.think_end, id("<tool_call>"))
    }
    pub fn piece(&self, id: i32) -> &[u8] { match self.bytes.get(id as usize) { Some(Some(b)) if !self.special[id as usize] => b, _ => &[] } }
}
/// Collects token bytes and releases only complete UTF-8.
#[derive(Default)] pub struct Utf8 { buf: Vec<u8> }
impl Utf8 {
    pub fn push(&mut self, b: &[u8], out: &mut String) {
        self.buf.extend_from_slice(b);
        loop { match std::str::from_utf8(&self.buf) {
            Ok(s) => { out.push_str(s); self.buf.clear(); return; }
            Err(e) => { let v = e.valid_up_to(); out.push_str(std::str::from_utf8(&self.buf[..v]).unwrap()); match e.error_len() { None => { self.buf.drain(..v); return; } Some(n) => { out.push('\u{fffd}'); self.buf.drain(..v + n); } } }
        } }
    }
    pub fn finish(&mut self, out: &mut String) { if !self.buf.is_empty() { out.push('\u{fffd}'); self.buf.clear(); } }
}
