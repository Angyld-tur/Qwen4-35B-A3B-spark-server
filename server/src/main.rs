mod api;
mod config;
mod engine;
mod json;
mod parse;
mod text;
use std::{future::IntoFuture, sync::Arc};

pub struct Served { pub cfg: config::Model, pub engine: Arc<engine::Engine>, pub text: text::Text, pub eos: Vec<i32>, pub vocab: Arc<json::Vocab>, pub started: std::time::Instant }
pub struct App { pub model: Served, pub users: config::Users, pub cfg: config::Config, pub seq: std::sync::atomic::AtomicU64, pub usage: std::sync::Mutex<std::collections::BTreeMap<String, [u64; 4]>> }

fn die(e: String) -> ! { eprintln!("qwen4-spark: {e}"); std::process::exit(1) }

#[tokio::main(worker_threads = 6)]
async fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = a.iter().position(|x| x == "--config").and_then(|i| a.get(i + 1)).cloned().unwrap_or_else(|| "config.toml".into());
    let cfg: config::Config = toml::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| die(format!("{path}: {e}")))).unwrap_or_else(|e| die(format!("{path}: {e}")));
    if let Some(i) = a.iter().position(|x| x == "user") { if let Err(e) = config::user_cmd(&cfg.users, &a[i + 1..]) { die(e); } return; }
    let users = config::Users::open(&cfg.users).unwrap_or_else(|e| die(e));
    if users.len() == 0 && !cfg.allow_anonymous { eprintln!("qwen4-spark: no users yet, every request will be refused; create one with `qwen4-spark user add NAME`"); }
    let model = { let m = &cfg.model;
        let text = text::Text::load(&m.path, m.template.as_deref()).unwrap_or_else(|e| die(e));
        let eos = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| text.token_id(t)).collect::<Vec<i32>>(); let vocab = Arc::new(text.vocab(eos.clone()));
        let engine = engine::Engine::open(&m.path, engine::Config { max_batch: m.max_batch, chunk: m.chunk, chunk_busy: m.chunk_busy, small: m.small_prompt, max_draft: m.max_draft, ngram: m.ngram as i32, decode_share: m.decode_share, draft_p: m.draft_p, kv_gb: m.kv_gb, snap_gb: m.snapshot_gb });
        eprintln!("qwen4-spark: {} ready, context {} tokens", m.name, engine.max_context);
        Served { cfg: m.clone(), engine, text, eos, vocab, started: std::time::Instant::now() }
    };
    let listen = std::env::var("QWEN4_LISTEN").unwrap_or_else(|_| cfg.listen.clone());
    let app = Arc::new(App { model, users, cfg, seq: 0.into(), usage: Default::default() });
    // several addresses, separated by commas, serve the same model
    let mut serving = tokio::task::JoinSet::new();
    for addr in listen.split(',').map(str::trim).filter(|a| !a.is_empty()) {
        let l = tokio::net::TcpListener::bind(addr).await.unwrap_or_else(|e| die(format!("{addr}: {e}")));
        eprintln!("qwen4-spark: listening on {addr}"); serving.spawn(axum::serve(l, api::router(app.clone())).into_future());
    }
    let stop = async { let mut t = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap(); tokio::select! { _ = tokio::signal::ctrl_c() => {} _ = t.recv() => {} } eprintln!("qwen4-spark: stopping"); };
    tokio::select! { Some(r) = serving.join_next() => { if let Ok(Err(e)) = r { die(e.to_string()); } } _ = stop => {} }
    std::process::exit(0);
}
