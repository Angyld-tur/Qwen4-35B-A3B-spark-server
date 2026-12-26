//! OpenAI-compatible HTTP interface.
use crate::{config::User, engine::{Event, Handle, Params}, json::{Guide, Schema}, parse::{Out, Parser}, text::Utf8, App, Served};
use axum::{body::{Body, Bytes}, extract::{DefaultBodyLimit, State}, http::{header, HeaderMap, StatusCode}, response::{IntoResponse, Response}, routing::{get, post}, Router};
use serde_json::{json, Map, Value};
use std::{sync::{atomic::Ordering::Relaxed, Arc}, time::{SystemTime, UNIX_EPOCH}};

type A = Arc<App>;
pub fn router(app: A) -> Router {
    Router::new().route("/health", get(|| async { "ok" })).route("/v1/models", get(models)).route("/metrics", get(metrics)).route("/v1/chat/completions", post(chat)).route("/v1/completions", post(completions)).route("/tokenize", post(tokenize)).route("/admin/tune", post(tune))
        .layer(DefaultBodyLimit::max(64 << 20)).with_state(app)
}
pub struct Fail(StatusCode, &'static str, String);
impl IntoResponse for Fail { fn into_response(self) -> Response { let mut r = (self.0, axum::Json(json!({"error": {"message": self.2, "type": self.1, "param": null, "code": self.0.as_u16()}}))).into_response(); if self.0 == StatusCode::UNAUTHORIZED { r.headers_mut().insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap()); } r } }
fn bad(m: impl Into<String>) -> Fail { Fail(StatusCode::BAD_REQUEST, "invalid_request_error", m.into()) }
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() }

fn auth(app: &App, h: &HeaderMap) -> Result<(String, User), Fail> {
    let k = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ").or(v.strip_prefix("bearer "))).or(h.get("x-api-key").and_then(|v| v.to_str().ok()));
    if let Some(u) = k.and_then(|k| app.users.find(k.trim())) { return Ok(u); }
    if app.cfg.allow_anonymous { return Ok(("anonymous".into(), User::default())); }
    Err(Fail(StatusCode::UNAUTHORIZED, "authentication_error", if k.is_some() { "invalid API key" } else { "missing API key" }.into()))
}
/// The served model, if the request names it, one of its aliases or none at all.
fn pick<'a>(app: &'a App, name: Option<&str>) -> Result<&'a Served, Fail> {
    let m = &app.model; match name { Some(n) if !n.is_empty() && m.cfg.name != n && !m.cfg.aliases.iter().any(|a| a == n) => Err(Fail(StatusCode::NOT_FOUND, "invalid_request_error", format!("The model `{n}` does not exist."))), _ => Ok(m) }
}
/// Counts running requests per user and enforces `max_parallel`; released on drop.
struct Slot { app: A, user: String }
impl Slot { fn take(app: &A, name: &str, u: &User) -> Result<Slot, Fail> { let mut r = app.users.running.lock().unwrap(); let c = r.entry(name.into()).or_insert(0); if u.max_parallel.map_or(false, |m| *c >= m) { return Err(Fail(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", format!("user {name} already has {c} requests running"))); } *c += 1; Ok(Slot { app: app.clone(), user: name.into() }) } }
impl Drop for Slot { fn drop(&mut self) { if let Some(c) = self.app.users.running.lock().unwrap().get_mut(&self.user) { *c -= 1; } } }

async fn models(State(app): State<A>, h: HeaderMap) -> Result<Response, Fail> {
    auth(&app, &h)?; let m = &app.model; let d: Vec<Value> = std::iter::once(&m.cfg.name).chain(&m.cfg.aliases).map(|n| json!({"id": n, "object": "model", "created": now() - m.started.elapsed().as_secs(), "owned_by": "qwen4-spark", "root": m.cfg.name, "max_model_len": m.engine.max_context})).collect();
    Ok(axum::Json(json!({"object": "list", "data": d})).into_response())
}
async fn metrics(State(app): State<A>, h: HeaderMap) -> Result<Response, Fail> {
    if !app.cfg.metrics_public { auth(&app, &h)?; } let mut o = String::new(); use std::fmt::Write;
    let m = &app.model; let s = m.engine.stats(); let l = format!("{{model=\"{}\"}}", m.cfg.name); for (n, t, v) in [("requests_running", "gauge", s.active as f64), ("requests_waiting", "gauge", s.waiting as f64), ("kv_pages_total", "gauge", s.pages_total as f64), ("kv_pages_free", "gauge", s.pages_free as f64), ("snapshots", "gauge", s.snaps as f64), ("steps_total", "counter", s.steps as f64), ("prefill_tokens_total", "counter", s.prompt_tokens as f64), ("cached_tokens_total", "counter", s.cached_tokens as f64), ("output_tokens_total", "counter", s.output_tokens as f64), ("draft_tokens_total", "counter", s.drafted as f64), ("draft_accepted_total", "counter", s.accepted as f64), ("preempted_total", "counter", s.preempted as f64), ("busy_seconds_total", "counter", s.busy_s)] { let _ = writeln!(o, "# TYPE qwen4_spark_{n} {t}\nqwen4_spark_{n}{l} {v}"); }
    for (u, c) in app.usage.lock().unwrap().iter() { for (n, v) in ["requests", "prompt_tokens", "cached_tokens", "completion_tokens"].iter().zip(c) { let _ = writeln!(o, "qwen4_spark_user_{n}_total{{user=\"{u}\"}} {v}"); } }
    Ok(([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], o).into_response())
}
/// Runtime scheduling knobs for administrators; returns the engine counters.
async fn tune(State(app): State<A>, h: HeaderMap, body: Bytes) -> Result<Response, Fail> {
    let (_, u) = auth(&app, &h)?; if !u.admin { return Err(Fail(StatusCode::FORBIDDEN, "permission_error", "administrators only".into())); }
    let b: Value = serde_json::from_slice(&body).map_err(|e| bad(e.to_string()))?; let m = pick(&app, b["model"].as_str())?; let i = |k: &str| b[k].as_i64().unwrap_or(-1) as i32;
    m.engine.tune(i("max_draft"), b["draft_p"].as_f64().unwrap_or(-1.0) as f32, i("chunk"), i("chunk_busy"), i("ngram"), b["decode_share"].as_f64().unwrap_or(-1.0) as f32); let s = m.engine.stats();
    Ok(axum::Json(json!({"steps": s.steps, "rows": s.rows, "busy_s": s.busy_s, "t_forward": s.t_forward, "t_draft": s.t_draft, "t_cpu": s.t_cpu, "output_tokens": s.output_tokens, "drafted": s.drafted, "accepted": s.accepted, "ngram_drafted": s.ngram_drafted, "ngram_accepted": s.ngram_accepted, "draft_passes": s.draft_passes, "prefill_tokens": s.prompt_tokens})).into_response())
}
async fn tokenize(State(app): State<A>, h: HeaderMap, body: Bytes) -> Result<Response, Fail> {
    auth(&app, &h)?; let b: Value = serde_json::from_slice(&body).map_err(|e| bad(e.to_string()))?; let m = pick(&app, b["model"].as_str())?;
    let t = if b.get("messages").is_some() { let r = render(m, &b)?; m.text.encode(&r.prompt) } else { m.text.encode(b["prompt"].as_str().ok_or(bad("missing prompt or messages"))?) };
    Ok(axum::Json(json!({"count": t.len(), "max_model_len": m.engine.max_context, "tokens": t})).into_response())
}

struct Rendered { prompt: String, thinking: bool, tools: Option<Vec<Value>>, forced: String, last_query: Option<usize> }
fn render(m: &Served, b: &Value) -> Result<Rendered, Fail> {
    let mut msgs = b["messages"].as_array().cloned().ok_or(bad("`messages` must be an array"))?;
    if msgs.is_empty() { return Err(bad("`messages` must not be empty")); }
    for x in &mut msgs {
        let o = x.as_object_mut().ok_or(bad("messages must be objects"))?;
        if !o.contains_key("role") { return Err(bad("message without role")); }
        if o.get("reasoning_content").map_or(true, Value::is_null) { if let Some(r) = o.get("reasoning").cloned() { o.insert("reasoning_content".into(), r); } }
        if let Some(c) = o.get_mut("tool_calls").and_then(Value::as_array_mut) { for t in c {  // arguments arrive as a JSON string, the template wants an object
            if let Some(f) = t.get_mut("function") { let a = match f.get("arguments") { Some(Value::String(s)) if s.trim().is_empty() => Some(json!({})), Some(Value::String(s)) => Some(serde_json::from_str::<Value>(s).ok().filter(Value::is_object).unwrap_or_else(|| json!({"arguments": s}))), None | Some(Value::Null) => Some(json!({})), _ => None }; if let Some(a) = a { f["arguments"] = a; } }
        } }
        if o.get("tool_calls").map_or(false, |c| c.is_null() || c.as_array().map_or(false, Vec::is_empty)) { o.remove("tool_calls"); }
    }
    let choice = &b["tool_choice"]; let none = choice == "none"; let tools = if none { None } else { b["tools"].as_array().filter(|t| !t.is_empty()).cloned() };
    let mut ctx = Map::new(); ctx.insert("add_generation_prompt".into(), b.get("add_generation_prompt").cloned().unwrap_or(json!(true))); ctx.insert("enable_thinking".into(), json!(m.cfg.enable_thinking));
    if let Some(e) = b.get("reasoning_effort").and_then(Value::as_str) { if e == "none" || e == "minimal" { ctx.insert("enable_thinking".into(), json!(false)); } else { ctx.insert("reasoning_effort".into(), json!(e)); } }
    if let Some(k) = b["chat_template_kwargs"].as_object() { for (n, v) in k { ctx.insert(n.clone(), v.clone()); } }
    let thinking = ctx["enable_thinking"] != json!(false);
    // the last genuine user query: turns after it keep their reasoning, everything before is stable across requests
    let lq = msgs.iter().rposition(|x| x["role"] == "user" && !x["content"].as_str().map_or(false, |s| s.trim().starts_with("<tool_response>")));
    let lead = msgs.iter().take_while(|x| x["role"] == "system").count().min(1); let has_sys = tools.is_some() || lead > 0;
    // number of <|im_start|> blocks up to and including that query (consecutive tool results share one block)
    let last_query = lq.map(|q| { let mut n = usize::from(has_sys); let mut prev_tool = false; for x in &msgs[lead..=q] { let t = x["role"] == "tool"; if !(t && prev_tool) { n += 1; } prev_tool = t; } n });
    ctx.insert("messages".into(), Value::Array(msgs)); if let Some(t) = &tools { ctx.insert("tools".into(), json!(t)); }
    let mut prompt = m.text.render(&Value::Object(ctx)).map_err(bad)?; let mut forced = String::new();
    if tools.is_some() && !thinking { let name = choice.pointer("/function/name").and_then(Value::as_str); if let Some(n) = name { forced = format!("<tool_call>\n<function={n}>\n"); } else if choice == "required" { forced = "<tool_call>\n<function=".into(); } prompt.push_str(&forced); }
    Ok(Rendered { prompt, thinking, tools, forced, last_query })
}
fn params(m: &Served, b: &Value, n_prompt: usize) -> Result<Params, Fail> {
    let d = &m.cfg.defaults; let f = |k: &str, a: Option<f32>, z: f32| -> f32 { b.get(k).and_then(Value::as_f64).map(|x| x as f32).or(a).unwrap_or(z) };
    let room = m.engine.max_context.saturating_sub(n_prompt + 1); if room < 1 { return Err(bad(format!("This model's maximum context length is {} tokens. Your prompt has {} tokens.", m.engine.max_context, n_prompt))); }
    let want = b.get("max_completion_tokens").or(b.get("max_tokens")).and_then(Value::as_i64).map(|x| x as i32).or(d.max_tokens); if want.map_or(false, |w| w < 1) { return Err(bad("max_tokens must be at least 1")); }
    let mut stop_ids = [0i32; 8]; let mut n = 0; for t in m.eos.iter().copied().chain(b["stop_token_ids"].as_array().into_iter().flatten().filter_map(Value::as_i64).map(|x| x as i32)).take(8) { stop_ids[n] = t; n += 1; }
    let seed = b["seed"].as_u64().unwrap_or_else(|| { let mut r = [0u8; 8]; let _ = getrandom::fill(&mut r); u64::from_le_bytes(r) }); let rep = f("repetition_penalty", d.repetition_penalty, 1.0); let top_p = f("top_p", d.top_p, 0.95);
    if !(top_p > 0.0 && top_p <= 1.0) { return Err(bad("top_p must be in (0, 1]")); } if rep <= 0.0 { return Err(bad("repetition_penalty must be positive")); }
    Ok(Params { temperature: f("temperature", d.temperature, 1.0), top_p, min_p: f("min_p", d.min_p, 0.0), presence: f("presence_penalty", d.presence_penalty, 0.0), frequency: f("frequency_penalty", None, 0.0), repetition: rep, top_k: b.get("top_k").and_then(Value::as_i64).map(|x| x as i32).or(d.top_k).unwrap_or(20), max_tokens: want.unwrap_or(i32::MAX).min(room as i32), ignore_eos: b["ignore_eos"].as_bool().unwrap_or(false) as i32, seed, stop_ids, n_stop: n as i32, ..Default::default() })
}
/// The JSON a request demands: OpenAI's `response_format`, or the names vLLM uses. Demands that cannot be met are refused.
fn forced_json(b: &Value) -> Result<Option<Arc<Schema>>, Fail> {
    let compile = |v: &Value| -> Result<Option<Arc<Schema>>, Fail> { let own; let v = match v { Value::String(s) => { own = serde_json::from_str(s).map_err(|e| bad(format!("invalid JSON schema: {e}")))?; &own } v => v }; Schema::compile(v).map(Some).map_err(bad) };
    let f = &b["response_format"]; let s = &b["structured_outputs"];
    match f["type"].as_str() {
        None if !f.is_null() => return Err(bad("response_format needs a `type`")), None | Some("text") => {} Some("json_object") => return Ok(Some(Schema::object())),
        Some("json_schema") => return match f.pointer("/json_schema/schema").or(f.get("schema")) { Some(v) => compile(v), None => Err(bad("response_format: json_schema needs a `schema`")) }, Some(t) => return Err(bad(format!("response_format of type `{t}` is not supported; use json_object or json_schema"))),
    }
    if !b["guided_json"].is_null() { return compile(&b["guided_json"]); } if !s["json"].is_null() { return compile(&s["json"]); } if s["json_object"] == true { return Ok(Some(Schema::object())); }
    for k in ["guided_regex", "guided_choice", "guided_grammar"] { if !b[k].is_null() { return Err(bad(format!("`{k}` is not supported"))); } } for k in ["regex", "choice", "grammar", "structural_tag"] { if !s[k].is_null() { return Err(bad(format!("structured_outputs: `{k}` is not supported"))); } }
    Ok(None)
}
fn stops(b: &Value) -> Vec<String> { match &b["stop"] { Value::String(s) if !s.is_empty() => vec![s.clone()], Value::Array(a) => a.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).collect(), _ => vec![] } }

/// Turns engine events into text, applying stop strings.
struct Reader { app: A, h: Handle, u: Utf8, stops: Vec<String>, hold: String, user: String, _slot: Slot }
enum Got { Text(String), End(String, &'static str, Event), Dead(String) }
impl Reader {
    async fn next(&mut self) -> Got {
        let Some(mut e) = self.h.next().await else { return Got::Dead("engine stopped".into()) }; let app = self.app.clone(); let m = &app.model; let mut s = String::new();
        while e.finish == 0 { match self.h.rx.try_recv() { Ok(x) => { self.feed(m, &e, &mut s); e = x; } Err(_) => break } } // coalesce what is already there
        self.feed(m, &e, &mut s); if e.finish != 0 { self.u.finish(&mut s); self.h_done(&e); }
        if e.finish == 4 { return Got::Dead("out of KV cache memory".into()); }
        if !self.stops.is_empty() {
            self.hold.push_str(&s); if let Some(i) = self.stops.iter().filter_map(|p| self.hold.find(p.as_str())).min() { self.hold.truncate(i); let t = std::mem::take(&mut self.hold); if e.finish == 0 { self.account(&e); } return Got::End(t, "stop", e); }
            let k = if e.finish != 0 { 0 } else { self.stops.iter().map(|p| (1..p.len()).rev().find(|&n| n <= self.hold.len() && self.hold.is_char_boundary(self.hold.len() - n) && p.as_bytes().starts_with(&self.hold.as_bytes()[self.hold.len() - n..])).unwrap_or(0)).max().unwrap() }; let r = self.hold.split_off(self.hold.len() - k); s = std::mem::replace(&mut self.hold, r);
        }
        if e.finish != 0 { return Got::End(s, if e.finish == 2 { "length" } else { "stop" }, e); } Got::Text(s)
    }
    fn feed(&mut self, m: &Served, e: &Event, s: &mut String) { for t in &e.tokens[..e.n as usize] { self.u.push(m.text.piece(*t), s); } }
    fn h_done(&self, e: &Event) { self.account(e); }
    fn account(&self, e: &Event) {
        { let mut u = self.app.usage.lock().unwrap(); let c = u.entry(self.user.clone()).or_default(); c[0] += 1; c[1] += e.prompt_tokens as u64; c[2] += e.cached_tokens as u64; c[3] += e.completion_tokens as u64; }
        eprintln!("{} prompt={} cached={} out={} ttft={:.3} total={:.3} tok/s={:.1} draft={}/{} finish={}", self.user, e.prompt_tokens, e.cached_tokens, e.completion_tokens, e.t_first, e.t_total, (e.completion_tokens - 1).max(0) as f64 / (e.t_total - e.t_first).max(1e-6), e.accepted, e.drafted, e.finish);
    }
}
fn usage(e: &Event) -> Value { json!({"prompt_tokens": e.prompt_tokens, "completion_tokens": e.completion_tokens, "total_tokens": e.prompt_tokens + e.completion_tokens, "prompt_tokens_details": {"cached_tokens": e.cached_tokens}}) }

fn sse(rx: tokio::sync::mpsc::Receiver<String>) -> Response {
    use futures_util::StreamExt; let s = tokio_stream::wrappers::ReceiverStream::new(rx).map(|s| Ok::<_, std::convert::Infallible>(Bytes::from(s)));
    Response::builder().header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8").header(header::CACHE_CONTROL, "no-cache").header("x-accel-buffering", "no").body(Body::from_stream(s)).unwrap()
}
async fn chat(State(app): State<A>, h: HeaderMap, body: Bytes) -> Result<Response, Fail> {
    let (user, u) = auth(&app, &h)?; let b: Value = serde_json::from_slice(&body).map_err(|e| bad(format!("invalid JSON: {e}")))?; let m = pick(&app, b["model"].as_str())?;
    if b["n"].as_i64().unwrap_or(1) != 1 { return Err(bad("only n = 1 is supported")); }
    let schema = forced_json(&b)?;
    let slot = Slot::take(&app, &user, &u)?; let r = render(m, &b)?; let toks = m.text.encode(&r.prompt); let mut p = params(m, &b, toks.len())?; let hints = m.text.hints(&toks, r.last_query);
    // a call that is already begun or demanded takes the place of the JSON answer
    let call = !r.forced.is_empty() || (r.tools.is_some() && (b["tool_choice"] == "required" || b["tool_choice"].is_object())); let guide = schema.filter(|_| !call).map(|s| { p.ignore_eos = 0; Guide::new(s, m.vocab.clone(), r.thinking, r.tools.is_some()) });
    let hd = m.engine.submit(&toks, &hints, &p, guide).ok_or(bad("the prompt does not fit into the context window"))?;
    let id = format!("chatcmpl-{:x}{:08x}", now(), app.seq.fetch_add(1, Relaxed)); let model = b["model"].as_str().filter(|s| !s.is_empty()).unwrap_or(&m.cfg.name).to_string(); let created = now();
    let mut rd = Reader { app: app.clone(), h: hd, u: Utf8::default(), stops: stops(&b), hold: String::new(), user, _slot: slot }; let mut ps = Parser::new(r.thinking, r.tools.as_ref(), &r.forced);
    let call_id = { let i = id.clone(); move |k: usize| format!("call_{}_{k}", &i[9..]) };
    if b["stream"].as_bool().unwrap_or(false) {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(256); let inc = b.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
        tokio::spawn(async move {
            let chunk = |d: Value, f: Option<&str>| format!("data: {}\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": d, "finish_reason": f}]}));
            let mut first = true; let mut o = vec![];
            loop {
                let (end, msg) = tokio::select! { g = rd.next() => match g { Got::Text(s) => { ps.push(&s, &mut o); (None, None) } Got::End(s, f, e) => { ps.push(&s, &mut o); ps.finish(f == "length", &mut o); (Some((f, e)), None) } Got::Dead(m) => (None, Some(m)) }, _ = tx.closed() => return };
                if let Some(m) = msg { let _ = tx.send(format!("data: {}\n\ndata: [DONE]\n\n", json!({"error": {"message": m, "type": "server_error"}}))).await; return; }
                let mut s = String::new(); if first { s.push_str(&chunk(json!({"role": "assistant", "content": ""}), None)); first = false; }
                for x in o.drain(..) { s.push_str(&chunk(match x { Out::Reasoning(t) => json!({"reasoning_content": t, "reasoning": t}), Out::Content(t) => json!({"content": t}), Out::ToolStart { index, name } => json!({"tool_calls": [{"index": index, "id": call_id(index), "type": "function", "function": {"name": name, "arguments": ""}}]}), Out::ToolArgs { index, delta } => json!({"tool_calls": [{"index": index, "function": {"arguments": delta}}]}) }, None)); }
                if let Some((f, e)) = end {
                    s.push_str(&chunk(json!({}), Some(if ps.calls > 0 && f == "stop" { "tool_calls" } else { f })));
                    if inc { s.push_str(&format!("data: {}\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage(&e)}))); }
                    s.push_str("data: [DONE]\n\n"); let _ = tx.send(s).await; return;
                }
                if !s.is_empty() && tx.send(s).await.is_err() { return; }
            }
        });
        return Ok(sse(rx));
    }
    let mut o = vec![]; let (f, e) = loop { match rd.next().await { Got::Text(s) => ps.push(&s, &mut o), Got::End(s, f, e) => { ps.push(&s, &mut o); ps.finish(f == "length", &mut o); break (f, e) } Got::Dead(m) => return Err(Fail(StatusCode::SERVICE_UNAVAILABLE, "server_error", m)) } };
    let (mut rs, mut ct, mut tc): (String, String, Vec<(String, String)>) = Default::default(); for x in o { match x { Out::Reasoning(t) => rs += &t, Out::Content(t) => ct += &t, Out::ToolStart { name, .. } => tc.push((name, String::new())), Out::ToolArgs { index, delta } => tc[index].1 += &delta } }
    let mut msg = json!({"role": "assistant", "content": if ct.is_empty() && !tc.is_empty() { Value::Null } else { json!(ct) }}); if !rs.is_empty() { msg["reasoning_content"] = json!(rs); msg["reasoning"] = json!(rs); }
    if !tc.is_empty() { msg["tool_calls"] = tc.iter().enumerate().map(|(i, (n, a))| json!({"id": call_id(i), "type": "function", "function": {"name": n, "arguments": a}})).collect(); }
    Ok(axum::Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": if !tc.is_empty() && f == "stop" { "tool_calls" } else { f }, "logprobs": null}], "usage": usage(&e)})).into_response())
}
async fn completions(State(app): State<A>, h: HeaderMap, body: Bytes) -> Result<Response, Fail> {
    let (user, u) = auth(&app, &h)?; let b: Value = serde_json::from_slice(&body).map_err(|e| bad(format!("invalid JSON: {e}")))?; let m = pick(&app, b["model"].as_str())?;
    let one = match &b["prompt"] { Value::Array(a) if a.len() == 1 && !a[0].is_number() => &a[0], x => x };
    let toks: Vec<i32> = match one { Value::String(s) => m.text.encode(s), Value::Array(a) if a.iter().all(Value::is_number) => a.iter().filter_map(Value::as_i64).map(|x| x as i32).collect(), _ => return Err(bad("`prompt` must be one string or one token array")) }; if toks.is_empty() || toks.iter().any(|t| *t < 0) { return Err(bad("empty or invalid prompt")); }
    let slot = Slot::take(&app, &user, &u)?; let mut p = params(m, &b, toks.len())?; if b.get("max_tokens").is_none() { p.max_tokens = p.max_tokens.min(16); } let hints = m.text.hints(&toks, None);
    let guide = forced_json(&b)?.map(|s| { p.ignore_eos = 0; Guide::new(s, m.vocab.clone(), false, false) }); let hd = m.engine.submit(&toks, &hints, &p, guide).ok_or(bad("the prompt does not fit into the context window"))?; let id = format!("cmpl-{:x}{:08x}", now(), app.seq.fetch_add(1, Relaxed)); let model = m.cfg.name.clone(); let created = now();
    let mut rd = Reader { app: app.clone(), h: hd, u: Utf8::default(), stops: stops(&b), hold: String::new(), user, _slot: slot };
    let obj = move |t: &str, f: Option<&str>| json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": t, "finish_reason": f, "logprobs": null}]});
    if b["stream"].as_bool().unwrap_or(false) {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(256);
        tokio::spawn(async move { loop { let g = tokio::select! { g = rd.next() => g, _ = tx.closed() => return }; let (s, end) = match g { Got::Text(t) if t.is_empty() => continue, Got::Text(t) => (format!("data: {}\n\n", obj(&t, None)), false), Got::End(t, f, e) => { let mut j = obj(&t, Some(f)); j["usage"] = usage(&e); (format!("data: {j}\n\ndata: [DONE]\n\n"), true) } Got::Dead(m) => (format!("data: {}\n\n", json!({"error": {"message": m}})), true) }; if tx.send(s).await.is_err() || end { return; } } });
        return Ok(sse(rx));
    }
    let mut s = String::new(); loop { match rd.next().await { Got::Text(t) => s += &t, Got::End(t, f, e) => { s += &t; let mut j = obj(&s, Some(f)); j["usage"] = usage(&e); return Ok(axum::Json(j).into_response()); } Got::Dead(m) => return Err(Fail(StatusCode::SERVICE_UNAVAILABLE, "server_error", m)) } }
}
