//! Server configuration (TOML) and the user database (hashed API keys, reloaded when the file changes).
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::{Arc, Mutex}, time::SystemTime};

#[derive(Deserialize, Clone)]
pub struct Config { #[serde(default = "d_listen")] pub listen: String, #[serde(default = "d_users")] pub users: String, #[serde(default)] pub allow_anonymous: bool, #[serde(default)] pub metrics_public: bool, pub model: Model }
#[derive(Deserialize, Clone)]
pub struct Model {
    pub name: String, #[serde(default)] pub aliases: Vec<String>, pub path: String, pub template: Option<String>,
    #[serde(default = "d8")] pub max_batch: i32, #[serde(default = "d_chunk")] pub chunk: i32, #[serde(default = "d_busy")] pub chunk_busy: i32, #[serde(default = "d_small")] pub small_prompt: i32, #[serde(default = "d_draft")] pub max_draft: i32, #[serde(default = "d_dp")] pub draft_p: f32, #[serde(default = "d_true")] pub ngram: bool, #[serde(default = "d_share")] pub decode_share: f32,
    #[serde(default = "d_kv")] pub kv_gb: f64, #[serde(default = "d_sn")] pub snapshot_gb: f64, #[serde(default)] pub defaults: Sampling, #[serde(default = "d_true")] pub enable_thinking: bool,
}
#[derive(Deserialize, Clone, Default)]
pub struct Sampling { pub temperature: Option<f32>, pub top_p: Option<f32>, pub top_k: Option<i32>, pub min_p: Option<f32>, pub presence_penalty: Option<f32>, pub repetition_penalty: Option<f32>, pub max_tokens: Option<i32> }
fn d_listen() -> String { "127.0.0.1:7200".into() } fn d_users() -> String { "users.toml".into() } fn d8() -> i32 { 8 } fn d_chunk() -> i32 { 4096 } fn d_busy() -> i32 { 2048 } fn d_small() -> i32 { 1024 } fn d_draft() -> i32 { 15 } fn d_share() -> f32 { 0.5 }
fn d_dp() -> f32 { 0.0 } fn d_kv() -> f64 { 9.0 } fn d_sn() -> f64 { 6.0 } fn d_true() -> bool { true }

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct User { pub key_sha256: Vec<String>, #[serde(default, skip_serializing_if = "Option::is_none")] pub max_parallel: Option<usize>, #[serde(default)] pub admin: bool, #[serde(default)] pub disabled: bool }
type Db = BTreeMap<String, User>;
pub struct Users { path: String, st: Mutex<(Option<SystemTime>, Arc<Db>)>, pub running: Mutex<BTreeMap<String, usize>> }
pub fn hash(k: &str) -> String { Sha256::digest(k.as_bytes()).iter().map(|b| format!("{b:02x}")).collect() }
fn read(path: &str) -> Result<Db, String> { match std::fs::read_to_string(path) { Ok(s) => toml::from_str(&s).map_err(|e| format!("{path}: {e}")), Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Db::new()), Err(e) => Err(format!("{path}: {e}")) } }
impl Users {
    pub fn open(path: &str) -> Result<Self, String> { let d = read(path)?; Ok(Users { path: path.into(), st: Mutex::new((mtime(path), Arc::new(d))), running: Default::default() }) }
    fn db(&self) -> Arc<Db> { let mut s = self.st.lock().unwrap(); let m = mtime(&self.path); if m != s.0 { match read(&self.path) { Ok(d) => { eprintln!("users: reloaded, {} entries", d.len()); s.1 = Arc::new(d); } Err(e) => eprintln!("users: keeping the old list: {e}") } s.0 = m; } s.1.clone() }
    /// Looks a key up by its hash; comparing digests leaks nothing useful about the key through timing.
    pub fn find(&self, key: &str) -> Option<(String, User)> { let h = hash(key); self.db().iter().find(|(_, u)| !u.disabled && u.key_sha256.iter().any(|k| *k == h)).map(|(n, u)| (n.clone(), u.clone())) }
    pub fn len(&self) -> usize { self.db().len() }
}
fn mtime(p: &str) -> Option<SystemTime> { std::fs::metadata(p).and_then(|m| m.modified()).ok() }

/// `qwen4-spark user add|key|disable|enable|remove|list NAME [--max-parallel N] [--admin]`
pub fn user_cmd(path: &str, a: &[String]) -> Result<(), String> {
    let mut db = read(path)?; let op = a.first().map(String::as_str).unwrap_or("list"); let opt = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    if op == "list" { for (n, u) in &db { println!("{n}\tkeys={}\tmax_parallel={}{}{}", u.key_sha256.len(), u.max_parallel.map_or("-".into(), |x| x.to_string()), if u.admin { "\tadmin" } else { "" }, if u.disabled { "\tdisabled" } else { "" }); } return Ok(()); }
    let name = a.get(1).ok_or("missing user name")?.clone();
    match op {
        "add" | "key" => {
            if op == "add" && db.contains_key(&name) { return Err(format!("user {name} exists (use `user key {name}` for another key)")); } if op == "key" && !db.contains_key(&name) { return Err(format!("no user {name}")); }
            let mut r = [0u8; 24]; getrandom::fill(&mut r).map_err(|e| e.to_string())?; let key = format!("sk-{}", r.iter().map(|b| format!("{b:02x}")).collect::<String>());
            let u = db.entry(name.clone()).or_default(); u.key_sha256.push(hash(&key)); if let Some(n) = opt("--max-parallel") { u.max_parallel = Some(n.parse().map_err(|_| "bad --max-parallel")?); } if a.iter().any(|x| x == "--admin") { u.admin = true; }
            println!("{key}"); eprintln!("key for {name} (shown once, only its hash is stored)");
        }
        "disable" | "enable" => db.get_mut(&name).ok_or(format!("no user {name}"))?.disabled = op == "disable",
        "remove" => { db.remove(&name).ok_or(format!("no user {name}"))?; }
        _ => return Err(format!("unknown command {op}")),
    }
    let tmp = format!("{path}.tmp"); std::fs::write(&tmp, toml::to_string(&db).unwrap()).map_err(|e| e.to_string())?;
    #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600)); }
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}
