# Third-party material

Nothing but the source code in this repository is distributed here: no weights, no tokenizer, no chat template, no libraries.

## Taken over

**ggml / llama.cpp** (https://github.com/ggml-org/llama.cpp, MIT). The 4-bit code book of `engine/tiles.h` and `engine/dense.cuh` (`T_NL4`) uses the 16 levels of the format IQ4_NL,
and the intermediate layout in `quant_nl4` follows its blocks.

    MIT License

    Copyright (c) 2023-2026 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Followed

- The structure of the model (`engine/`, `tools/reference.py`) follows the published checkpoint and modelling code of Qwen4-35B-A3B and its NVFP4 version (Apache-2.0).
- NVFP4 is a number format by NVIDIA. The packing of the weights follows the checkpoint.
- The HTTP interface follows the OpenAI API; some names of request fields (`chat_template_kwargs`, `guided_json`, `structured_outputs`, `/tokenize`) follow vLLM. No code of vLLM is contained.
- Ideas from the literature: gated DeltaNet, speculative decoding with rejection sampling, drafting by prompt lookup, rotation with Hadamard matrices before coarse quantisation.

## Linked when building

**CUDA runtime** (NVIDIA CUDA Toolkit End User License Agreement). `nvcc` links it statically into `build/libengine.so`. Whoever passes on that file has to follow the terms of the
toolkit for redistributable parts.

**libgomp, libstdc++** (GPL-3.0 with the GCC Runtime Library Exception), linked dynamically.

**Rust crates**, fetched by Cargo in the versions of `server/Cargo.lock` and linked statically into `build/qwen4-spark`. Whoever passes on that file has to include their licence texts (the tool
`cargo about` can collect them). All licences are permissive:

| Licence | Crates |
|---|---|
| MIT or Apache-2.0 (in some cases with a further choice) | 97, among them futures, getrandom, hashbrown, indexmap, rand, rayon, regex, serde, serde_json, sha2, toml |
| MIT | 30, among them axum, hyper, tokio, tower, tracing, onig (with the C library Oniguruma, BSD-2-Clause) |
| Apache-2.0 | 7: esaxx-rs, memo-map, minijinja, minijinja-contrib, spm_precompiled, sync_wrapper, tokenizers |
| Unlicense or MIT | 2: aho-corasick, memchr |
| others | foldhash (Zlib), matchit (MIT and BSD-3-Clause), ryu (Apache-2.0 or BSL-1.0), unicode-ident (MIT or Apache-2.0, and Unicode-3.0), zerocopy (BSD-2-Clause, Apache-2.0 or MIT) |
