#!/usr/bin/env python3
"""Exact, slow PyTorch version of Qwen4-35B-A3B that reads the same NVFP4 checkpoint. It serves as the reference for the engine and tells what
each of the engine's roundings costs (needs torch with CUDA, safetensors, numpy).

    tools/reference.py MODEL_DIR TOKENS.i32 N VARIANT...      N: number of tokens, a few thousand at most

VARIANT is "none" (only what the checkpoint itself has rounded) or a comma list of roundings that the engine makes:
    hc gdn attn rt lm   weights and inputs in 8 bits: stream mixing, recurrent layers, attention, router, output head
    sh4                 shared expert in NVFP4 (it is BF16 in the checkpoint)
    igs                 one activation scale per layer instead of one per expert
    f16                 residual streams in half precision
or "noact": experts without the 4-bit rounding of their inputs.
With OUT=DIR the streams after every layer of the first variant are written to DIR (tools/compare_layers.py).
"""
import glob, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)
dev = "cuda"
folder, token_file, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = np.fromfile(token_file, np.int32)[:N].astype(np.int64)
T, H, HC, EOS = len(ids), 2048, 4, 248044               # tokens, width, streams, end of text
B0 = "model.language_model."
files, cache, V = {}, {}, set()
for f in sorted(glob.glob(folder + "/*.safetensors")):
    h = safe_open(f, "pt", device="cpu")
    for k in h.keys():
        files[k] = h


def raw(k):
    return files[k].get_tensor(k)


def get(k):
    if k not in cache:
        t = raw(k).to(dev)
        cache[k] = t.float() if t.dtype == torch.bfloat16 else t
    return cache[k]


# ---- roundings ----
FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=dev)
MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev)
E4 = torch.float8_e4m3fn


def nvfp4(x, g):
    """x rounded to NVFP4 with the global scale g: an FP8 scale for every 16 values."""
    b = x.reshape(*x.shape[:-1], -1, 16)
    s = (b.abs().amax(-1, keepdim=True) / 6 * g).clamp(max=448).to(E4).float()
    s = torch.where(s == 0, torch.full_like(s, 2.0**-9), s)
    v = (b * g / s).clamp(-6, 6)
    return (FP4[:8][torch.bucketize(v.abs(), MID)] * torch.sign(v) * s / g).reshape(x.shape)


def int8(x, g=128):
    p = -x.shape[-1] % g
    b = F.pad(x, (0, p)).reshape(*x.shape[:-1], -1, g)
    s = b.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    return ((b / s).round() * s).reshape(*x.shape[:-1], -1)[..., : x.shape[-1]]


def linear(x, name, group):
    w = get(name + ".weight")
    return int8(x) @ int8(w, 64 if w.shape[1] % 128 else 128).T if group in V else x @ w.T


# ---- pieces ----
def rms(x, gain, g=None):
    s = x.shape
    x = x.reshape(*s[:-1], -1, g or s[-1])
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(s) * gain


def gain(name):                                           # most norms are stored as gain minus one
    return 1 + get(name + ".weight").reshape(-1)


freq = torch.arange(T, device=dev).float()[:, None] / 1e7 ** (torch.arange(0, 64, 2, device=dev).float() / 64)
COS, SIN = torch.cat([freq, freq], -1).cos(), torch.cat([freq, freq], -1).sin()


def rope(x, c=COS, s=SIN):                                # turns the first 64 dimensions
    a, b = x[..., :64], x[..., 64:]
    return torch.cat([a * c[:, None] + torch.cat([-a[..., 32:], a[..., :32]], -1) * s[:, None], b], -1)


def read(x, p, inject=True):
    """Mixed input of a block from the four streams, and the weights with which its output is added to them."""
    n = rms(x, gain(p + ".hc_norm"), H)
    m = torch.sigmoid(linear(F.silu(linear(n, p + ".input_mix_weight_down", "hc") / HC), p + ".input_mix_weight_up", "hc"))
    y = (m * n).reshape(T, HC, H).mean(1)
    return (y, 2 * torch.sigmoid(linear(n, p + ".block_inject_weight", "hc") / HC)) if inject else y


def conv(x, w, dilation=1):                               # causal, one filter per channel
    k = w.shape[-1]
    return F.conv1d(F.pad(x.T, ((k - 1) * dilation, 0))[None], w.reshape(-1, 1, k), groups=x.shape[1], dilation=dilation)[0].T


@torch.jit.script
def scan(q, k, v, beta, g):
    S = torch.zeros(32, 128, 128, device=q.device)
    out = torch.empty_like(v)
    for t in range(q.shape[0]):
        S = S * g[t][:, None, None]
        r = torch.bmm(k[t][:, None], S)[:, 0]
        S = S + k[t][:, :, None] * ((v[t] - r) * beta[t][:, None])[:, None]
        out[t] = torch.bmm(q[t][:, None], S)[:, 0]
    return out


def gated_deltanet(x, p):
    qkv, z, b, a = (linear(x, p + n, "gdn") for n in (".in_proj_qkv", ".in_proj_z", ".in_proj_b", ".in_proj_a"))
    qkv = F.silu(conv(qkv, get(p + ".conv1d.weight")))
    q, k, v = qkv[:, :2048].reshape(T, 16, 128), qkv[:, 2048:4096].reshape(T, 16, 128), qkv[:, 4096:].reshape(T, 32, 128)
    unit = lambda t: t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)
    g = torch.exp(-torch.exp(get(p + ".A_log").reshape(-1)) * F.softplus(a + get(p + ".dt_bias").reshape(-1)))
    o = scan((unit(q) / math.sqrt(128)).repeat_interleave(2, 1), unit(k).repeat_interleave(2, 1), v, torch.sigmoid(b), g)
    o = rms(o, get(p + ".norm.weight").reshape(-1)) * torch.sigmoid(z.reshape(T, 32, 128))
    return linear(o.reshape(T, -1), p + ".out_proj", "gdn")


def attention(x, p):
    """16 query heads on 2 heads of keys and values. A token sees the best 512 blocks of 4 positions and the unfinished block at the end."""
    qg = linear(x, p + ".q_proj", "attn").reshape(T, 16, 512)
    q, gate = qg[..., :256], qg[..., 256:]
    k, v = linear(x, p + ".k_proj", "attn").reshape(T, 2, 256), linear(x, p + ".v_proj", "attn").reshape(T, 2, 256)
    q, k = rope(rms(q, gain(p + ".q_norm"))), rope(rms(k, gain(p + ".k_norm")))
    i = linear(x, p + ".indexer.index_qk_proj", "attn")
    blocks = T // 4
    iq = rope(rms(i[:, :512].reshape(T, 4, 128), gain(p + ".indexer.q_layernorm")))
    ik = rms(i[: blocks * 4, 512:].reshape(blocks, 4, 128).mean(1), gain(p + ".indexer.k_layernorm"))
    ik = rope(ik[:, None], COS[: blocks * 4 : 4], SIN[: blocks * 4 : 4])[:, 0]
    score = torch.einsum("qhd,bd->qhb", iq, ik).relu().sum(1)
    n = (torch.arange(T, device=dev) + 1) // 4              # finished blocks a token can see
    score = score.masked_fill(torch.arange(blocks, device=dev)[None] >= n[:, None], -math.inf)
    keep = torch.zeros(T, blocks, dtype=torch.bool, device=dev)
    keep.scatter_(1, score.topk(min(512, blocks), 1).indices, True)
    keep &= score > -math.inf
    mask = F.pad(keep.repeat_interleave(4, 1), (0, T - blocks * 4))
    t = torch.arange(T, device=dev)
    mask |= (t[None] >= (n * 4)[:, None]) & (t[None] <= t[:, None])
    s = torch.einsum("qhgd,khd->hgqk", q.reshape(T, 2, 8, 256), k) / 16
    o = torch.einsum("hgqk,khd->qhgd", s.masked_fill(~mask, -math.inf).softmax(-1), v).reshape(T, 16, 256) * torch.sigmoid(gate)
    return linear(o.reshape(T, -1), p + ".o_proj", "attn")


def expert_matrix(n):
    """An NVFP4 matrix of the checkpoint as floats, and the global scale of its input."""
    if n not in cache:
        cache[n] = raw(n + ".weight").to(dev), raw(n + ".weight_scale").to(dev).float(), float(raw(n + ".weight_scale_2")), float(raw(n + ".input_scale"))
    p, s, g, i = cache[n]
    p = p.to(torch.uint8).long()
    w = FP4[torch.stack([p & 15, p >> 4], -1).flatten(1)]
    return (w.view(w.shape[0], -1, 16) * s.reshape(w.shape[0], -1, 1)).reshape(w.shape) * g, 1 / i


def experts(x, p):
    w, e = linear(x, p + ".gate", "rt").softmax(-1).topk(8, -1)
    w = w / w.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    act = (lambda h, g: h) if "noact" in V else nvfp4
    if "igs" in V:
        layer = min(1 / float(raw(f"{p}.experts.{i}.{n}.input_scale")) for i in range(256) for n in ("gate_proj", "up_proj"))
    for i in e.unique().tolist():
        t, s = torch.where(e == i)
        h, q = x[t], f"{p}.experts.{i}."
        (G, gg), (U, gu), (D, gd) = (expert_matrix(q + n) for n in ("gate_proj", "up_proj", "down_proj"))
        if "igs" in V:
            gg = gu = layer
        out.index_add_(0, t, act(F.silu(act(h, gg) @ G.T) * (act(h, gu) @ U.T), gd) @ D.T * w[t, s, None])
    W, act = [get(f"{p}.shared_expert.{n}.weight") for n in ("gate_proj", "up_proj", "down_proj")], lambda h: h
    if "sh4" in V:
        act = lambda h: nvfp4(h, 448 * 6 / float(h.abs().max()))
        W = [act(w) for w in W]
    return out + torch.sigmoid(linear(x, p + ".shared_expert_gate", "rt")) * (act(F.silu(act(x) @ W[0].T) * (act(x) @ W[1].T)) @ W[2].T)


def ngram_rows():
    """Rows of the n-gram memory: 8 heads hash two tokens, 8 hash three. An end of text cuts the context."""
    E = B0 + "layers.1.ple.ple_embedding."
    mult = [int(v) for v in raw(E + "layer_multipliers")]
    off, size = (raw(E + n).reshape(-1).tolist() for n in ("ngram_heads_offsets", "ngram_heads_vocab_sizes"))
    signed = lambda v: v - (1 << 64) if v >> 63 else v
    per = files[E + "ngram_embedding.shard_0.weight"].get_slice(E + "ngram_embedding.shard_0.weight").get_shape()[0]
    out = []
    for t in range(T):
        tok, inside = [int(ids[t])], True
        for back in (1, 2):
            inside = inside and t - back >= 0 and ids[t - back] != EOS
            tok.append(int(ids[t - back]) if inside else EOS)
        x0, x1, x2 = (signed((tok[i] * mult[i]) & (1 << 64) - 1) for i in range(3))
        rows = [(x0 ^ x1 if h < 8 else x0 ^ x1 ^ x2) % int(size[h]) + int(off[h]) for h in range(16)]
        shard = lambda r: E + f"ngram_embedding.shard_{r // per}.weight"
        out.append(torch.stack([files[shard(r)].get_slice(shard(r))[r % per] for r in rows]).reshape(-1))
    e = torch.stack(out).to(dev)
    return (e.view(E4) if e.dtype == torch.uint8 else e).float() * float(raw(E + "ngram_embedding.weight_scale"))


def add_ngrams(x, e):
    P = B0 + "layers.1.ple."
    key = rms(linear(e, P + "key_proj", "ple"), gain(P + "norm_key"), H).reshape(T, HC, H)
    query = rms(x, gain(P + "norm_query"), H).reshape(T, HC, H)
    g = (key * query).sum(-1, keepdim=True) / math.sqrt(H)
    g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    v = (torch.sigmoid(g) * linear(e, P + "value_proj", "ple")[:, None]).reshape(T, -1)
    return x + v + F.silu(conv(rms(v, gain(P + "norm_conv"), H), get(P + "conv1d.weight"), 3))


# ---- the model ----
embedding = raw(B0 + "embed_tokens.weight")[torch.from_numpy(ids)].to(dev).float()
memory = ngram_rows()
target = torch.from_numpy(ids[1:]).to(dev)
base = None
out = os.environ.get("OUT")
for number, variant in enumerate(sys.argv[4:]):
    V = set(variant.split(","))
    t0 = time.time()
    store = (lambda x: x.half().float()) if "f16" in V else (lambda x: x)
    x = embedding.repeat(1, HC)
    for l in range(40):
        p = f"{B0}layers.{l}"
        if l == 1:
            x = store(add_ngrams(x, memory))
        y, j = read(x, p + ".attn_hyper_connection")
        o = attention(y, p + ".self_attn") if l % 4 == 3 else gated_deltanet(y, p + ".linear_attn")
        x = store(x + (o[:, None] * j[..., None]).reshape(T, -1))
        y, j = read(x, p + ".mlp_hyper_connection")
        x = store(x + (experts(y, p + ".mlp")[:, None] * j[..., None]).reshape(T, -1))
        if out and number == 0:
            np.save(f"{out}/x{l}.npy", x.half().cpu().numpy())
    lp = linear(read(x, B0 + "hyper_connection_mixer", False), "lm_head", "lm").log_softmax(-1)
    nll = -lp[:-1].gather(1, target[:, None])[:, 0]
    s = f"{variant:28s} NLL {float(nll.mean()):.5f}  second half {float(nll[T // 2 :].mean()):.5f}"
    if base is None:
        base = lp, nll
    else:
        kl = torch.cat([(a.exp() * (a - b)).sum(-1) for a, b in zip(base[0].split(512), lp.split(512))])
        d = nll - base[1]
        s += f"  KL {float(kl.mean()):.5f}  difference {float(d.mean()):+.5f} +- {float(d.std() / len(d) ** 0.5):.5f}"
    print(s, f"{time.time() - t0:.0f} s", flush=True)
