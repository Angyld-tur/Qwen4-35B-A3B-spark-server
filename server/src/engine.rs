//! Safe wrapper around the C interface of the inference core (engine/api.h).
use std::{collections::HashMap, ffi::CString, os::raw::{c_char, c_int, c_void}, sync::{Arc, Mutex}};
use crate::json::Guide;
use tokio::sync::mpsc;

#[repr(C)] #[derive(Clone, Copy, Debug)]
pub struct Config { pub max_batch: c_int, pub chunk: c_int, pub chunk_busy: c_int, pub small: c_int, pub max_draft: c_int, pub ngram: c_int, pub decode_share: f32, pub draft_p: f32, pub kv_gb: f64, pub snap_gb: f64 }
#[repr(C)] #[derive(Clone, Copy, Debug)]
pub struct Params { pub temperature: f32, pub top_p: f32, pub min_p: f32, pub presence: f32, pub frequency: f32, pub repetition: f32, pub top_k: c_int, pub max_tokens: c_int, pub ignore_eos: c_int, pub seed: u64, pub stop_ids: [c_int; 8], pub n_stop: c_int,
    pub guide: *mut c_void, pub guide_valid: Option<extern "C" fn(*const c_void, c_int, c_int) -> c_int>, pub guide_advance: Option<extern "C" fn(*mut c_void, c_int)>, pub guide_force: Option<extern "C" fn(*const c_void) -> c_int>, pub guide_free: Option<extern "C" fn(*mut c_void)> }
unsafe impl Send for Params {}   // `guide` is set only on the copy that goes to the engine
unsafe impl Sync for Params {}
impl Default for Params { fn default() -> Self { unsafe { std::mem::zeroed() } } }
extern "C" fn guide_valid(g: *const c_void, t: c_int, top: c_int) -> c_int { unsafe { &*(g as *const Guide) }.allows(t, top != 0) as c_int }
extern "C" fn guide_advance(g: *mut c_void, t: c_int) { unsafe { &mut *(g as *mut Guide) }.advance(t) }
extern "C" fn guide_force(g: *const c_void) -> c_int { unsafe { &*(g as *const Guide) }.force() }
extern "C" fn guide_free(g: *mut c_void) { drop(unsafe { Box::from_raw(g as *mut Guide) }) }
#[repr(C)] #[derive(Clone, Copy, Debug)]
pub struct Event { pub id: i64, pub n: c_int, pub tokens: [c_int; 32], pub logprobs: [f32; 32], pub finish: c_int, pub prompt_tokens: c_int, pub cached_tokens: c_int, pub completion_tokens: c_int, pub drafted: c_int, pub accepted: c_int, pub t_queue: f64, pub t_first: f64, pub t_total: f64 }
#[repr(C)] #[derive(Clone, Copy, Debug, Default)]
pub struct Stats { pub active: c_int, pub waiting: c_int, pub pages_total: c_int, pub pages_free: c_int, pub snaps: c_int, pub steps: i64, pub prompt_tokens: i64, pub cached_tokens: i64, pub output_tokens: i64, pub drafted: i64, pub accepted: i64, pub busy_s: f64, pub t_forward: f64, pub t_draft: f64, pub t_cpu: f64, pub ngram_drafted: i64, pub ngram_accepted: i64, pub draft_passes: i64, pub rows: i64, pub preempted: i64 }

#[repr(C)] struct Raw { _p: [u8; 0] }
extern "C" {
    fn os_open(dir: *const c_char, cfg: *const Config) -> *mut Raw;
    fn os_submit(e: *mut Raw, t: *const c_int, n: c_int, p: *const Params, h: *const c_int, nh: c_int) -> i64;
    fn os_cancel(e: *mut Raw, id: i64);
    fn os_poll(e: *mut Raw, o: *mut Event, max: c_int, ms: c_int) -> c_int;
    fn os_get_stats(e: *mut Raw, s: *mut Stats);
    fn os_tune(e: *mut Raw, k: c_int, p: f32, c: c_int, b: c_int, g: c_int, d: f32);
    fn os_max_context(e: *mut Raw) -> c_int;
}
#[derive(Clone, Copy)] struct Ptr(*mut Raw);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

pub struct Engine { p: Ptr, sinks: Mutex<HashMap<i64, mpsc::UnboundedSender<Event>>>, pub max_context: usize }
/// A running request; dropping it cancels the generation.
pub struct Handle { e: Arc<Engine>, pub id: i64, pub rx: mpsc::UnboundedReceiver<Event>, done: bool }

impl Engine {
    pub fn open(dir: &str, cfg: Config) -> Arc<Self> {
        let d = CString::new(dir).unwrap();
        let p = Ptr(unsafe { os_open(d.as_ptr(), &cfg) });
        let e = Arc::new(Engine { p, sinks: Mutex::new(HashMap::new()), max_context: unsafe { os_max_context(p.0) } as usize });
        let w = e.clone();
        std::thread::spawn(move || loop {
            let mut ev = [unsafe { std::mem::zeroed::<Event>() }; 64];
            let n = unsafe { os_poll(w.p.0, ev.as_mut_ptr(), 64, 1000) } as usize;
            if n == 0 { continue; }
            let mut s = w.sinks.lock().unwrap();
            for x in &ev[..n] {
                if let Some(tx) = s.get(&x.id) { let _ = tx.send(*x); }
                if x.finish != 0 { s.remove(&x.id); }
            }
        });
        e
    }
    pub fn submit(self: &Arc<Self>, tokens: &[i32], hints: &[i32], p: &Params, guide: Option<Guide>) -> Option<Handle> {
        let mut p = *p; if let Some(g) = guide { p.guide = Box::into_raw(Box::new(g)) as *mut c_void; p.guide_valid = Some(guide_valid); p.guide_advance = Some(guide_advance); p.guide_force = Some(guide_force); p.guide_free = Some(guide_free); }   // the engine frees it
        let (tx, rx) = mpsc::unbounded_channel();
        let mut s = self.sinks.lock().unwrap(); // held across submit so no event can arrive unrouted
        let id = unsafe { os_submit(self.p.0, tokens.as_ptr(), tokens.len() as c_int, &p, hints.as_ptr(), hints.len() as c_int) };
        if id < 0 { return None; }
        s.insert(id, tx);
        Some(Handle { e: self.clone(), id, rx, done: false })
    }
    pub fn tune(&self, k: i32, p: f32, c: i32, b: i32, g: i32, d: f32) { unsafe { os_tune(self.p.0, k, p, c, b, g, d) } }
    pub fn stats(&self) -> Stats { let mut s = Stats::default(); unsafe { os_get_stats(self.p.0, &mut s) }; s }
}
impl Handle {
    pub async fn next(&mut self) -> Option<Event> { let e = self.rx.recv().await; if e.map_or(true, |e| e.finish != 0) { self.done = true; } e }
}
impl Drop for Handle { fn drop(&mut self) { if !self.done { unsafe { os_cancel(self.e.p.0, self.id) } } } }
