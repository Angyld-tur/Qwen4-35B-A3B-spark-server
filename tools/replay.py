#!/usr/bin/env python3
"""Replay recorded agent sessions against an OpenAI-compatible endpoint and report latency and throughput.

Every worker runs one session turn by turn, the next turn as soon as the answer to the last one is complete (closed loop). The first turn is
a cold prompt, later turns continue from the prefix cache. The prompts are the recorded ones: what the model answers is measured, not used.

    KEY=... tools/replay.py --data tools/example.json -c 2 --turns 12 --sampling

Data: a JSON list of sessions
    id        any string, unique
    tools     list of tools as in the API, may be empty
    thinking  whether the session was recorded with thoughts
    messages  the whole conversation as in the API, including the answers with tool calls and the results of the tools
    turns     list of requests: `msg` messages were sent, the answer had `out` tokens; `pause` (optional): seconds the client waited before it
"""
import argparse, concurrent.futures as cf, http.client, json, os, statistics, time, urllib.parse

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--url", default="http://127.0.0.1:7200")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--data", required=True)
ap.add_argument("-c", type=int, default=1, help="sessions at the same time")
ap.add_argument("--sessions", type=int, help="use the first N sessions (default: as many as run at the same time)")
ap.add_argument("--turns", type=int, default=8, help="at most this many turns per session")
ap.add_argument("--maxwall", type=float, default=1e9, help="start no further turn after this many seconds")
ap.add_argument("--pauses", type=float, default=0, help="wait the recorded pause before a turn, at most this many seconds")
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--sampling", action="store_true", help="usual sampling instead of --temperature: 1.0 / 0.95 / 20 with thoughts, else 0.7 / 0.8 / 20 and a presence penalty of 0.5")
ap.add_argument("--salt", default=str(time.time()), help="text put before every system prompt, so that nothing of an earlier run is in the cache")
ap.add_argument("--json", help="append the result to this file")
a = ap.parse_args()
url, key = urllib.parse.urlparse(a.url), os.environ.get("KEY", "none")


def ask(s, t):
    messages = [dict(m) for m in s["messages"][: t["msg"]]]
    messages[0]["content"] = f"[{a.salt}/{s['id'][:20]}]\n" + messages[0]["content"]
    body = {"model": a.model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": int(t["out"] * 1.25) + 8,
            "temperature": a.temperature, "chat_template_kwargs": {"enable_thinking": s["thinking"]}}
    if s["tools"]:
        body["tools"] = s["tools"]
    if a.sampling:
        body.update(dict(temperature=1.0, top_p=0.95, top_k=20) if s["thinking"] else dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.5))
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
    t0 = time.time()
    first = usage = None
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json", "authorization": "Bearer " + key})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{r.status} {r.read()[:500]}")
    for line in r:
        if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
            continue
        d = json.loads(line[6:])
        usage = d.get("usage") or usage
        for ch in d.get("choices", []):
            if any(ch["delta"].get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                first = first or time.time()
    t1 = time.time()
    first = first or t1
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return dict(ttft=first - t0, total=t1 - t0, decode=t1 - first, prompt=usage["prompt_tokens"], cached=cached, out=usage["completion_tokens"], recorded=t["out"])


def worker(sessions):
    out = []
    for s in sessions:
        for i, t in enumerate(s["turns"][: a.turns]):
            if time.time() - start > a.maxwall:
                return out
            if a.pauses and i:
                time.sleep(min(a.pauses, t.get("pause", 0)))
            out.append(dict(ask(s, t), cold=i == 0))
    return out


sessions = json.load(open(a.data))[: a.sessions or a.c]
start = time.time()
with cf.ThreadPoolExecutor(a.c) as ex:
    R = [r for f in [ex.submit(worker, sessions[i :: a.c]) for i in range(a.c)] for r in f.result()]
wall = time.time() - start
cold, warm = [r for r in R if r["cold"]], [r for r in R if not r["cold"]]
mean = lambda x: statistics.mean(x) if x else 0
total = lambda k, rows=R: sum(r[k] for r in rows)
part = lambda k, p: sorted(r[k] for r in warm)[int(p * (len(warm) - 1))] if warm else 0
res = dict(
    parallel=a.c, wall=wall, requests=len(R), out_tokens=total("out"), total_tps=total("out") / wall,
    session_tps=(total("out") - len(R)) / max(1e-9, total("decode")),            # tokens per second of one session while it writes
    cold_ttft=mean([r["ttft"] for r in cold]), cold_prefill_tps=total("prompt", cold) / max(1e-9, total("ttft", cold)),
    warm_ttft=mean([r["ttft"] for r in warm]), warm_new=mean([r["prompt"] - r["cached"] for r in warm]), reuse=total("cached", warm) / max(1, total("prompt", warm)),
    warm_turn=mean([r["total"] for r in warm]),
    even_turn=mean([r["ttft"] + r["recorded"] * r["decode"] / max(1, r["out"] - 1) for r in warm]),   # turn time at the recorded length of the answer
    ttft_p50=part("ttft", 0.5), ttft_p90=part("ttft", 0.9), turn_p50=part("total", 0.5), turn_p90=part("total", 0.9),
)
print(
    "{parallel} sessions, {requests} requests in {wall:.0f} s, {out_tokens} tokens: {total_tps:.1f} tok/s in total, {session_tps:.1f} per session\n"
    "  first turns: {cold_ttft:.2f} s to the first token ({cold_prefill_tps:.0f} prompt tok/s)\n"
    "  later turns: {warm_ttft:.2f} s (median {ttft_p50:.2f}, 90 % {ttft_p90:.2f}), {warm_new:.0f} new tokens, {reuse:.0%} from the cache, "
    "{warm_turn:.1f} s per turn (median {turn_p50:.1f}, 90 % {turn_p90:.1f}), {even_turn:.1f} s at the recorded length".format(**res)
)
if a.json:
    open(a.json, "a").write(json.dumps(res) + "\n")
