/* C interface between the inference core and the HTTP server. All functions are thread-safe. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct os_engine os_engine;
typedef struct {
  int max_batch; /* concurrent sequences on the GPU */
  int chunk; /* prefill tokens per step while nothing is decoding */
  int chunk_busy; /* prefill tokens per step while other sequences decode */
  int small; /* prompts up to this length run in prefill steps of their own, before longer ones */
  int max_draft; /* speculative tokens per step (0 disables) */
  int ngram; /* 1: also draft by prompt lookup */
  float decode_share; /* decode-only time after each large prefill chunk, relative to the chunk time */
  float draft_p; /* stop drafting once the cumulative draft probability falls below this; 0: decided by measured step times */
  double kv_gb, snap_gb; /* memory for KV pages and for recurrent-state snapshots */
} os_config;
typedef struct {
  float temperature, top_p, min_p, presence, frequency, repetition;
  int top_k, max_tokens, ignore_eos;
  uint64_t seed;
  int stop_ids[8];
  int n_stop;
  /* Optional constraint on the answer (forced JSON); all null without one. The engine owns `guide` from os_submit on and frees it with
     guide_free, also when os_submit refuses the request. Called from the engine's thread, one token after the other. `top`: the token is the model's first choice. */
  void* guide;
  int (*guide_valid)(const void*, int token, int top);
  void (*guide_advance)(void*, int token);
  int (*guide_force)(const void*);
  void (*guide_free)(void*);
} os_params;
typedef struct {
  int64_t id;
  int n;
  int tokens[32];
  float logprobs[32];
  int finish; /* 0 running, 1 stop token, 2 length, 3 cancelled, 4 error */
  int prompt_tokens, cached_tokens, completion_tokens, drafted, accepted;
  double t_queue, t_first, t_total; /* seconds since submission, valid at finish */
} os_event;
typedef struct {
  int active, waiting, pages_total, pages_free, snaps;
  int64_t steps, prompt_tokens, cached_tokens, output_tokens, drafted, accepted;
  double busy_s;
  double t_forward, t_draft, t_cpu;
  int64_t ngram_drafted, ngram_accepted, draft_passes, rows, preempted;
} os_stats;
os_engine* os_open(const char* model_dir, const os_config* cfg);
/* hints: token positions worth snapshotting (message boundaries), ascending */
int64_t os_submit(os_engine*, const int* tokens, int n, const os_params*, const int* hints, int n_hints);
void os_cancel(os_engine*, int64_t id);
int os_poll(os_engine*, os_event* out, int max, int timeout_ms);
void os_get_stats(os_engine*, os_stats*);
/* adjust scheduling at runtime (values < 0 keep the current setting) */
void os_tune(os_engine*, int max_draft, float draft_p, int chunk, int chunk_busy, int ngram, float decode_share);
int os_max_context(os_engine*);
void os_close(os_engine*);
#ifdef __cplusplus
}
#endif
