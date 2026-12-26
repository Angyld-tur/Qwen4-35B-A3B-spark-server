#!/usr/bin/env python3
"""Exact retrieval from long prompts: a list of numbered entries whose values look alike, and questions for single ones.

    KEY=... tools/needle.py [--url http://127.0.0.1:7200] [--contexts 1] [--questions 12] [--lines 4000]

A model gets some of these wrong; run it against two servers to see whether they miss the same ones.
"""
import argparse, json, os, random, urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--url", default="http://127.0.0.1:7200")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--contexts", type=int, default=1, choices=range(1, 9))
ap.add_argument("--questions", type=int, default=12)
ap.add_argument("--lines", type=int, default=4000)
a = ap.parse_args()
total = right = 0
for c in range(a.contexts):
    value = lambda i: i * (37, 101, 211, 307, 401, 503, 601, 701)[c] % 1009
    text = "\n".join(f"Line {i}: the value of entry {i} is {value(i)}." for i in range(a.lines))
    wrong = []
    rnd = random.Random(c)
    for q in [rnd.randrange(a.lines) for _ in range(a.questions)]:
        messages = [{"role": "user", "content": text + f"\n\nWhat is the value of entry {q}? Answer only with the number."}]
        body = {"model": a.model, "temperature": 0, "max_tokens": 20, "chat_template_kwargs": {"enable_thinking": False}, "messages": messages}
        head = {"authorization": "Bearer " + os.environ.get("KEY", "none"), "content-type": "application/json"}
        with urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), head), timeout=600) as h:
            answer = json.load(h)["choices"][0]["message"]["content"].strip(" *\n")
        total += 1
        right += answer == str(value(q))
        if answer != str(value(q)):
            same = [i for i in range(a.lines) if str(value(i)) == answer]
            wrong.append(f"{q}: {answer} instead of {value(q)}" + (f" (that is entry {min(same, key=lambda i: abs(i - q))})" if same else ""))
    print(f"context {c}: {a.questions - len(wrong)} of {a.questions} right", "; ".join(wrong), flush=True)
print(f"{right} of {total} right")
