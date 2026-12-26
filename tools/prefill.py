#!/usr/bin/env python3
"""How fast is a long prompt read, and how fast are answers written at that length?

    KEY=... tools/prefill.py --text README.md 'engine/*' -- 32 64 128 160 256      (lengths in thousands of tokens)

One request at a time. The prompts are random paragraphs of the text files in a new order every time, so nothing comes from a cache.
"""
import argparse, glob, json, os, random, time, urllib.error, urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("lengths", nargs="+", type=int)
ap.add_argument("--text", nargs="+", required=True, help="text files or patterns")
ap.add_argument("--url", default="http://127.0.0.1:7200")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--tokens", type=int, default=128, help="length of the answer")
a = ap.parse_args()
files = [f for p in a.text for f in sorted(glob.glob(p, recursive=True)) if os.path.isfile(f)]
paragraphs = [p.strip() for f in files for p in open(f, errors="replace").read().split("\n") if len(p.strip()) > 20]


def ask(text, n):
    body = dict(model=a.model, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, stream=True, stream_options=dict(include_usage=True))
    head = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("KEY", "none")}
    t0 = time.time()
    first = last = None
    usage = {}
    with urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), head), timeout=3600) as h:
        for line in h:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            if d.get("choices") and any(d["choices"][0]["delta"].get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                last = time.time()
                first = first or last
    return first - t0, last - first, usage


def prompt(chars):
    out, n = [f"Note {random.getrandbits(64):x}."], 0
    while n < chars:
        i = random.randrange(len(paragraphs))
        q = paragraphs[i : i + random.randrange(5, 30)]
        out += q
        n += sum(map(len, q)) + len(q)
    return "\n".join(out)[:chars] + "\n\nSummarise what this collection is about, in detail."


ratio = 24000 / ask(prompt(24000), 4)[2]["prompt_tokens"]     # characters per token
for k in a.lengths:
    want = min(k * 1024, 256 * 1024 - 2048)                   # room for the answer
    for i in range(5):                                        # the length in tokens is an estimate; at the limit of the context a little less is tried
        try:
            first, rest, u = ask(prompt(int(want * ratio * 0.98**i)), a.tokens)
            break
        except urllib.error.HTTPError as e:
            if e.code != 400 or i == 4:
                raise
    p, n = u["prompt_tokens"], u["completion_tokens"]
    ratio = ratio * 0.3 + 0.7 * ratio * want / p
    print(f"{p:7d} tokens: first token after {first:6.2f} s, {p / first:6.0f} tok/s read, {(n - 1) / rest if rest else 0:5.1f} tok/s written", flush=True)
