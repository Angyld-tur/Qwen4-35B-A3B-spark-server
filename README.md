# Qwen4-35B-A3B on the NVIDIA DGX Spark

An inference server for one model on one machine: Qwen4-35B-A3B with NVFP4 weights on the DGX Spark. The engine is written in C++ and CUDA for
exactly this pair, the server in Rust offers the usual OpenAI-compatible interface. On recorded agent sessions it generates 1.7 to 2.1 times as
many tokens per second as vLLM with drafts on the same checkpoint (see [Results](#results)).

What it does

- up to 8 requests at the same time with continuous batching, 262,144 tokens of context
- speculative decoding with the draft layer of the model and by looking up repeated text
- prefix cache: later turns of a conversation continue from saved states of the recurrent layers
- chat with thoughts, tool calls, forced JSON (`json_object`, `json_schema`), streaming
- users with their own API keys, limits per user, Prometheus metrics

What it does not do: other models or checkpoints in other formats, other graphics processors, several GPUs, images, embeddings.

## Requirements

| | |
|---|---|
| Machine | NVIDIA DGX Spark or another machine with the GB10 (the kernels are compiled for `sm_121a` only) |
| Memory | 38 GB for the engine with the settings in `config.toml` (23 GB of them for the model and its buffers), and room for the file cache: the n-gram table (20 GB) and the embedding are read from the mapped checkpoint |
| Disk | 47 GB for the checkpoint |
| Driver, CUDA | tested with driver 580.196 and the CUDA toolkit 13.0; the CUDA runtime is linked statically, a running server needs only the driver |
| Compiler | the `nvcc` of the toolkit with GCC 13, and a current Rust toolchain (tested with 1.101) |
| System | tested with Ubuntu 24.04 (DGX OS); at run time glibc, libstdc++ and libgomp are needed |

## The checkpoint

The engine reads the safetensors files of an NVFP4 checkpoint as they are, there is no conversion step. It was developed and measured with

    HostedPower/RadixArk-Qwen4-35B-A3B-NVFP4-Language-Optimized-v3.2        (Hugging Face, Apache-2.0)

a derivative of `RadixArk/Qwen4-35B-A3B-NVFP4` in which only the output head was changed. The original has the same tensors and should work too, but
that has not been tested. The names and formats of the tensors are fixed in `engine/model.cuh`: experts in NVFP4 (packed 4-bit values with FP8 scales),
everything else in BF16.

The model directory has to contain

    config.json  *.safetensors  tokenizer.json  chat_template.jinja

In the checkpoint named above the last two lie in the folder `tokenizer-compat/`. Copy them to the weights:

```bash
hf download HostedPower/RadixArk-Qwen4-35B-A3B-NVFP4-Language-Optimized-v3.2 --local-dir models/qwen4-35b-a3b
cd models/qwen4-35b-a3b && cp tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja .
```

**Another draft layer.** The checkpoint contains a draft (MTP) layer, and the engine uses it. A layer you have trained yourself can be put beside the model
directory as `models/qwen4-35b-a3b.mtp.safetensors` (or anywhere, with `QWEN4_DRAFT=FILE`). The file holds the tensors of the layer, `mtp.*`, with the names,
shapes and formats of the checkpoint; whatever it contains replaces the original. Drafts change only the speed: the sampling keeps the distribution of the
model whatever the draft layer proposes.

## Build

```bash
./build.sh          # build/libengine.so and build/qwen4-spark
./build.sh test     # unit tests of the server, and build/engine_test
```

This takes about a minute. Cargo fetches the crates in `server/Cargo.lock` from crates.io the first time.

## Start

```bash
./start.sh user add alice --admin     # prints a key once, only its hash is stored in users.toml
./start.sh                            # reads config.toml, loads for half a minute from a warm file cache, then listens on 127.0.0.1:7200
```

```bash
curl http://127.0.0.1:7200/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is a residual stream?"}], "reasoning_effort": "low", "stream": true}'
```

The server speaks plain HTTP. If it is to be reached from other machines, put a reverse proxy with TLS in front of it.

## Interface

| Path | |
|---|---|
| `POST /v1/chat/completions` | chat with tools, streaming and forced JSON |
| `POST /v1/completions` | plain text or token ids |
| `GET /v1/models` | name, aliases and context length |
| `POST /tokenize` | token ids and their number for `prompt` or `messages` |
| `GET /metrics` | Prometheus metrics |
| `GET /health` | `ok` once the model is loaded |
| `POST /admin/tune` | changes scheduling while the server runs and returns its counters; administrators only |

Fields of a request beyond the obvious ones:

- `reasoning_effort`: `low`, `high`, `xhigh` and `off` are what the chat template of the model knows, `none` and `minimal` turn thoughts off. Other values are answered
  with the error of the template. The same is possible with `chat_template_kwargs`, e.g. `{"enable_thinking": false}`.
- Thoughts come back as `reasoning_content` (and as `reasoning`), also in the stream. Send them back with the messages, the template decides what it keeps.
- `tools`, `tool_choice` (`auto`, `none`; `required` and a named function begin the call for the model when thoughts are off). Arguments are streamed.
- `response_format` with `json_object` or `json_schema`, also `guided_json` and `structured_outputs`. The answer is guaranteed to match unless it runs into the token limit.
  A schema that cannot be guaranteed is refused with an error. Regular expressions, choices and grammars are not supported.
- `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`, `stop_token_ids`, `ignore_eos`, `max_tokens` or
  `max_completion_tokens`. `n` above 1 and `logprobs` are not supported.
- `usage.prompt_tokens_details.cached_tokens` says how much of the prompt came from the cache.

**Keys.** `./start.sh user add NAME [--max-parallel N] [--admin]`, `user key NAME` (one more key), `user disable`, `user enable`, `user remove`, `user list`. The running server
notices changes at once. A key is sent as `Authorization: Bearer KEY` or `x-api-key: KEY`. With `allow_anonymous = true` requests without a key are served as well.

## Settings

`config.toml` explains every setting. The ones that matter most:

- `max_batch`, `kv_gb`, `snapshot_gb` decide how much memory is taken. 9 GB hold 740,000 tokens of keys and values.
- `chunk`, `chunk_busy`, `decode_share` decide how much a long prompt slows down the answers beside it.
- `max_draft = 0` turns drafts off.

Environment variables:

| | |
|---|---|
| `QWEN4_CONFIG` | another configuration file for `start.sh` |
| `QWEN4_LISTEN` | overrides `listen` |
| `QWEN4_DRAFT` | file with another draft layer |
| `QWEN4_NO_DRAFTS` | the draft layer is not used at all |
| `QWEN4_8BIT_INPUTS` | keeps the input matrices of the recurrent and attention layers in 8 instead of 4 bits: slightly closer to the original, 1 to 8 % slower |
| `QWEN4_FULL_HEAD` | exact scores for the whole vocabulary instead of the best candidates, for measurements |
| `QWEN4_TRACE` | file that gets one line per step with times and row counts |

## Results

One DGX Spark, one server at a time. vLLM 0.34 ran on the same checkpoint with its own draft method (MTP, 3 to 5 tokens depending on the number of requests),
prefix cache, an FP8 key-value cache and at most 8 requests.

**Agent sessions.** 24 recorded sessions of coding agents with tools and prompts of up to several ten thousand tokens, the first 12 turns of each, 1 to 8 sessions at the same time, every
session sends its next request as soon as it has the answer, the usual sampling (temperature 1.0 with thoughts), 150 seconds per row. Measured with `tools/replay.py`.

| Sessions | tok/s in total: vLLM | this server | | tok/s per session: vLLM | this server |
|---|---|---|---|---|---|
| 1 | 83 | 170 | 2.1x | 104 | 214 |
| 2 | 114 | 219 | 1.9x | 70 | 142 |
| 4 | 156 | 272 | 1.7x | 47 | 90 |
| 6 | 166 | 324 | 1.9x | 33 | 71 |
| 8 | 188 | 342 | 1.8x | 29 | 65 |

Both servers used the draft layer of the checkpoint. Single runs scatter by a few percent.

"Per session" is the speed while a session writes; "in total" includes the time for reading prompts. The recordings are private and not part of this repository.
`tools/example.json` shows their format with two small invented sessions, which are too short for a meaningful measurement: record your own.

**Long prompts**, one at a time and nothing cached (`tools/prefill.py`):

| | 30,000 to 170,000 tokens | about 250,000 tokens |
|---|---|---|
| reading, this server | 6,650 to 6,900 tok/s | 6,450 tok/s |
| reading, vLLM | 6,600 to 7,200 tok/s | 6,350 tok/s |

At these lengths answers are written with 130 to 158 tok/s (vLLM 57 to 74 on similar, not the same text).

**Accuracy**

Mean negative log-likelihood of a text of 8,000 tokens; lower is closer to the text, and the first row is what the checkpoint itself can do.

| | |
|---|---|
| exact PyTorch version (`tools/reference.py`) | 1.152 |
| vLLM 0.34 | 1.143 to 1.145 |
| this server, input matrices in 8 bits (`QWEN4_8BIT_INPUTS=1`) | 1.154 to 1.161 |
| this server as configured (4 bits) | 1.160 to 1.168 |

The ranges are repetitions with chunks of 2,048 tokens and with decode steps of 4. Layer by layer the streams differ from the exact version by 5 % after the first layer and 25 % after the last one
(median over 1,024 tokens). Two runs of the same build differ by 23 % after the last layer as well: small differences in the order of additions grow on the way, without a visible effect on the likelihood.

Finding single entries in a list of 4,000 similar lines (90,000 tokens, `tools/needle.py`) is hard for the model itself: 7 of 12 questions were right here, 6 of 12 with vLLM,
with the same wrong answers (run with a German version of the list).

## Known limits

- **Results are not reproducible to the last bit.** The outputs of the experts are added in the order in which they finish. The same request with the same seed can
  therefore give another answer, as with most servers under load.
- **Rounding.** The checkpoint is NVFP4 only for the experts. The engine rounds the other matrices as well: input matrices of the recurrent and attention layers to 4 bits (code book with a scale for
  32 values), the other ones to 8 bits, the shared expert and the experts of the draft layer to NVFP4, activations to 8 bits or NVFP4, keys and values to 8 bits. *Accuracy* shows what this costs.
- **The output head** scores the vocabulary roughly first and only the best candidates exactly (at least 256 of 248,320 tokens). Sampling with a temperature far above 1 and without `top_k` therefore misses the far tail.
- **Memory is taken at the start** and does not grow. When keys and values run out, a request that is still reading its prompt goes back into the queue.
- The context ends at 262,144 tokens, or earlier with a small `kv_gb`.
- The code was written for speed on one machine. Sizes of the model are constants, and nothing else is checked for.

## How it works

**The model.** 40 layers, each with a mixing block and 256 experts of which 8 are used per token, plus one shared expert. The residual consists of four streams of 2,048 values. Before every block they are
normalised, weighted by a small gated network and averaged into one input; the output is added to each stream with a weight of its own (`streams.cuh`). Three of four layers
are gated DeltaNet, a recurrence with a 128 x 128 matrix per head as state (`gdn.cuh`). Every fourth layer is attention in which a token sees only the 512 blocks of four
positions that a small index finds best (`attention.cuh`). Before the second layer rows of a large table are added that are found by hashing the last two and three tokens; the CPU
gathers them from the mapped file while it prepares the batch.

**Matrix products.** The tensor cores multiply small integers and FP8 fast, so everything is brought into such formats when the model is loaded. Dense matrices take int8 activations and hold either
int8 or 4-bit indices into 16 levels (`dense.cuh`), experts stay in NVFP4 (`moe.cuh`). Weights are stored in the order in which the tensor cores want them, so that a kernel
loads whole words and never shuffles. For most kernels there are two forms, one for the few rows of a decode step and one for the thousands of a prompt.

**The experts.** The router fills a list of work units (an expert and up to 32 of its tokens, 128 while reading prompts), and the blocks of one kernel take units from a common counter, so no
block waits for a large one. Outputs are added with atomic operations.

**The recurrence.** Decode steps contain drafts that may be rejected, so the state is never updated in place: a step keeps its updates as a list of low rank, and the next step first folds the accepted ones into the state.
Prompts are processed in blocks of 16 tokens.

**The output head** has 248,320 rows. A copy with 2 bits per value, rotated with Hadamard matrices so that the rounding error spreads evenly, gives a first look at all of them; the best candidates are
then scored exactly in FP8 (`head.cuh`). The draft layer uses its own small head with the 24,576 most frequent tokens and those that occur in the current texts.

**Drafts.** After every step the draft layer proposes tokens, one pass per token, up to 15. If the last tokens have occurred before, their continuation is taken instead. The scheduler
measures how often drafts of a given probability survive and what a further row or pass costs, and stops where another draft would not pay off. Accepted or not, the result follows the
distribution of the model exactly (rejection sampling).

**The scheduler** (`scheduler.h`) puts decode rows and pieces of prompts into common steps. Short prompts go first; after a large piece of a prompt the running answers get time
of their own. Keys and values are stored in pages of 256 tokens, which conversations share. A recurrent state cannot be cut back to an earlier position, so snapshots are taken where
later requests are likely to continue: after the system prompt, after the last question, before the answer and every 8,000 to 16,000 tokens.

**The server** (`server/`) renders the chat template, caches the tokens of every message, parses thoughts and tool calls out of the stream and decides for forced JSON which tokens may follow.

| | |
|---|---|
| `engine/` | the inference core; `api.h` is its interface, `model.cuh` the place to start reading |
| `server/` | HTTP server |
| `tests/engine_test.cu` | likelihood of a text, rollback and snapshots, timings, dumps of all layers |
| `tests/api_check.py` | checks of a running server |
| `tools/replay.py`, `prefill.py`, `needle.py` | measurements against any OpenAI-compatible server |
| `tools/reference.py`, `compare_layers.py`, `tokens.py` | exact PyTorch version of the model and the comparison with the engine |

To repeat the likelihood measurement:

```bash
python3 tools/tokens.py models/qwen4-35b-a3b some-text.txt /tmp/text.i32 8000
build/engine_test models/qwen4-35b-a3b /tmp/text.i32 nll 2048 -4
```

## Licence

This project is released under the [MIT licence](LICENSE). Parts taken from others and the licences of the libraries are listed in [THIRD_PARTY.md](THIRD_PARTY.md). The weights have a licence of their own.
