#!/usr/bin/env python3
"""Checks of the HTTP interface against a running server.

    KEY=... tests/api_check.py [--url http://127.0.0.1:7200] [--model qwen4-35b-a3b] [--users "./start.sh user"]

--users: command that manages the users of this server; with it the limits of a second user are checked too (the user "api-check" is
created and removed again). Answers come from a model, so a single failure of a content check is no proof of a defect.
"""
import argparse, http.client, json, os, subprocess, sys, threading, time, urllib.parse

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--url", default="http://127.0.0.1:7200")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--users")
a = ap.parse_args()
url, M, KEY = urllib.parse.urlparse(a.url), a.model, os.environ.get("KEY", "none")
failures = 0


def request(body, path="/v1/chat/completions", key=KEY, method="POST", read=True):
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    c.request(method, path, None if body is None else json.dumps(body), {"authorization": "Bearer " + key, "content-type": "application/json"})
    r = c.getresponse()
    if not read:
        return c, r
    t = r.read().decode()
    try:
        return r.status, json.loads(t)
    except ValueError:
        return r.status, t


def stream(body):
    s, t = request(dict(body, stream=True, stream_options={"include_usage": True}))
    return s, [json.loads(x[6:]) for x in t.splitlines() if x.startswith("data: ") and x != "data: [DONE]"] if isinstance(t, str) else []


def ok(name, passed, info=""):
    global failures
    failures += not passed
    print(("ok   " if passed else "FAIL ") + name, "" if passed else info, flush=True)


def tool(name, description, required, **properties):
    p = {"type": "object", "properties": {k: {"type": v} for k, v in properties.items()}, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": p}}


def user(text):
    return [{"role": "user", "content": text}]


def content(d):
    return d["choices"][0]["message"].get("content") if isinstance(d, dict) and "choices" in d else None


def parse(t):
    try:
        return json.loads(t)
    except (TypeError, ValueError):
        return None


WEATHER = tool("get_weather", "Weather for a city", ["city"], city="string", days="integer")
READ = tool("read_file", "Read a file", ["path"], path="string")
WRITE = tool("write", "Write a file", ["path", "content"], path="string", content="string")
ASK = "What will the weather be like in Oslo for the next 3 days? Use the tool."
PLAIN = {"model": M, "temperature": 0, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}}
THINK = {"chat_template_kwargs": {"enable_thinking": True}}
POEM = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 3, "maxLength": 60},
        "mood": {"enum": ["happy", "sad", "neutral"]},
        "date": {"type": "string", "format": "date"},
        "verses": {
            "type": "array", "minItems": 2, "maxItems": 2,
            "items": {"type": "object", "properties": {"no": {"type": "integer", "minimum": 1, "maximum": 9}, "text": {"type": "string"}}, "required": ["no", "text"]},
        },
        "score": {"anyOf": [{"type": "number", "minimum": 0, "maximum": 1}, {"type": "null"}]},
    },
    "required": ["title", "mood", "date", "verses", "score"],
    "additionalProperties": False,
}


def is_poem(t):
    j = parse(t)
    if not isinstance(j, dict) or list(j) != POEM["required"]:
        return False
    try:
        time.strptime(j["date"], "%Y-%m-%d")
    except ValueError:
        return False
    verses = len(j["verses"]) == 2 and all(list(v) == ["no", "text"] and 1 <= v["no"] <= 9 for v in j["verses"])
    return 3 <= len(j["title"]) <= 60 and j["mood"] in ("happy", "sad", "neutral") and verses and (j["score"] is None or 0 <= j["score"] <= 1)


def forced_json():
    """16 requests at once: the grammar has to hold beside other streams, with drafts and at temperature 1."""
    obj = {"response_format": {"type": "json_object"}}
    schema = {"response_format": {"type": "json_schema", "json_schema": {"name": "poem", "strict": True, "schema": POEM}}}
    poem = user("Write a poem of two verses about the sea. No JSON, only verse.")

    def run(i):
        b = dict(PLAIN, max_tokens=4000, temperature=i % 2, seed=i)
        if i < 4:
            s, d = request(dict(b, messages=user("Name three rivers and their length in km as a JSON object."), **obj))
            return "json_object", s == 200 and isinstance(parse(content(d)), dict) and d["choices"][0]["finish_reason"] == "stop", d
        if i < 8:
            s, d = request(dict(b, messages=poem, **schema))
            return "json_schema against the prompt", s == 200 and is_poem(content(d)), d
        if i < 10:
            s, d = request(dict(b, max_tokens=16000, messages=user("Which city has the Eiffel Tower? Answer briefly in prose."), **{**THINK, **schema}))
            return "json_schema after thoughts", s == 200 and is_poem(content(d)) and len(d["choices"][0]["message"].get("reasoning_content") or "") > 10, d
        if i < 12:
            s, e = stream(dict(b, messages=poem, **schema))
            t = "".join(c["delta"].get("content") or "" for x in e for c in x["choices"])
            return "json_schema streamed", s == 200 and is_poem(t), t
        if i == 12:
            s, d = request(dict(PLAIN, messages=user(ASK), tools=[WEATHER, READ], **obj))
            return "a call or JSON when both are possible", s == 200 and (d["choices"][0]["finish_reason"] == "tool_calls" or isinstance(parse(content(d)), dict)), d
        if i == 13:
            s, d = request(dict(PLAIN, messages=user("What is 2+2? Answer as JSON, without a tool."), tools=[WEATHER, READ], **obj))
            return "JSON beside tools", s == 200 and isinstance(parse(content(d)), dict), d
        if i == 14:
            s, d = request({"model": M, "prompt": "A poem:", "max_tokens": 2000, "temperature": 0, **schema}, "/v1/completions")
            return "json_schema in completions", s == 200 and is_poem(d["choices"][0]["text"]), d
        s, d = request(dict(b, messages=poem, guided_json=POEM))
        return "guided_json", s == 200 and is_poem(content(d)), d

    result = [None] * 16
    threads = [threading.Thread(target=lambda i=i: result.__setitem__(i, run(i))) for i in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for r in result:
        ok(*(r or ("JSON request", False, "no answer")))


def chat():
    s, d = request(dict(PLAIN, messages=user(ASK), tools=[WEATHER, READ]))
    calls = d["choices"][0]["message"].get("tool_calls") or [{"function": {"arguments": ""}}]
    ok("tool call", d["choices"][0]["finish_reason"] == "tool_calls" and parse(calls[0]["function"]["arguments"]) == {"city": "Oslo", "days": 3}, d)
    s, e = stream(dict(PLAIN, messages=user(ASK), tools=[WEATHER, READ]))
    t = "".join(t["function"].get("arguments") or "" for x in e for c in x["choices"] for t in c["delta"].get("tool_calls") or [])
    ok("streamed tool call, with usage", parse(t) == {"city": "Oslo", "days": 3} and any(x.get("usage") for x in e), t)
    s, d = request(dict(PLAIN, messages=user("Hello!"), tools=[WEATHER, READ], tool_choice={"type": "function", "function": {"name": "read_file"}}))
    ok("named tool_choice", d["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file", d)
    s, d = request(dict(PLAIN, messages=user("The weather in Rome?"), tools=[WEATHER, READ], tool_choice="none"))
    ok("tool_choice none", s == 200 and not d["choices"][0]["message"].get("tool_calls"), d)
    s, d = request(dict(PLAIN, messages=user("Count from 1 to 20, separated by commas."), stop=["7"]))
    ok("stop string", "6" in content(d) and "7" not in content(d) and d["choices"][0]["finish_reason"] == "stop", d)
    s, d = request({**PLAIN, **THINK, "messages": user("What is 17*23? Answer only with the number."), "max_tokens": 3000})
    ok("thoughts apart from the answer", "391" in (content(d) or "") and len(d["choices"][0]["message"].get("reasoning_content") or "") > 10 and "</think>" not in content(d), d)
    s, d = request(dict(PLAIN, messages=user("Write a long essay."), max_tokens=20))
    ok("length limit", d["choices"][0]["finish_reason"] == "length" and d["usage"]["completion_tokens"] == 20, d)
    s, d = request(dict(PLAIN, messages=user("Use the tool to write a Python file of 200 lines to /tmp/a.py."), max_tokens=120, tools=[WRITE]))
    calls = d["choices"][0]["message"].get("tool_calls") or []
    ok("a truncated call stays incomplete", d["choices"][0]["finish_reason"] == "length" and calls and parse(calls[0]["function"]["arguments"]) is None, d)
    out = []
    add = lambda i: out.append(content(request(dict(PLAIN, messages=user(f"What is {i}+{i}? Only the number."), max_tokens=10))[1]).strip() == str(2 * i))
    threads = [threading.Thread(target=add, args=(i,)) for i in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    ok("12 requests at once", sum(out) == 12, out)


def long_prompts():
    value = lambda i: i * 37 % 1009
    text = "\n".join(f"Line {i}: the value of entry {i} is {value(i)}." for i in range(4000))
    question = lambda i: dict(PLAIN, messages=user(text + f"\n\nWhat is the value of entry {i}? Answer only with the number."), max_tokens=20)
    asked = (2718, 311, 700, 3100)
    r = [request(question(q))[1] for q in asked]
    n = r[0]["usage"]["prompt_tokens"]
    ok(f"prefix reuse with {n} tokens", all(x["usage"]["prompt_tokens_details"]["cached_tokens"] > 0.7 * n for x in r[1:]), [x["usage"] for x in r])
    ok("answers from that prompt (the model itself misses some)", sum(str(value(q)) in content(x) for q, x in zip(asked, r)) >= 2, [content(x) for x in r])
    s, d = request({"model": M, "messages": user("word " * 300000), "max_tokens": 5})
    ok("context overflow is refused", s == 400, (s, str(d)[:200]))


def protocol():
    c, r = request(dict(PLAIN, messages=user("Write a very long story."), max_tokens=20000, stream=True), read=False)
    r.read(500)
    r.close()
    c.close()
    time.sleep(1)
    s, t = request(None, "/metrics", method="GET")
    running = [x for x in str(t).splitlines() if "requests_running{" in x]
    ok("a closed connection ends the request", running and all(float(x.split()[-1]) == 0 for x in running), running)
    ok("unknown model", request({"model": "nope", "messages": []})[0] == 404)
    ok("malformed messages", request({"model": M, "messages": "x"})[0] == 400)
    s, d = request({"model": M, "messages": user("x"), "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"not": {}}}}})
    ok("impossible schema is refused", s == 400 and "response_format" in str(d), d)
    s, d = request(None, "/v1/models", method="GET")
    ok("list of models", s == 200 and M in [m["id"] for m in d["data"]], d)


def second_user(command):
    ok("wrong key", request({"model": M, "messages": []}, key="wrong")[0] == 401)
    subprocess.run([*command, "remove", "api-check"], capture_output=True)
    key = subprocess.run([*command, "add", "api-check", "--max-parallel", "1"], capture_output=True, text=True).stdout.strip()
    time.sleep(2)
    hi = {"model": M, "messages": user("Hi"), "max_tokens": 5}
    ok("a new user works at once", request(hi, key=key)[0] == 200)
    ok("no administrator rights", request({}, "/admin/tune", key=key)[0] == 403)
    c, r = request(dict(PLAIN, messages=user("A long story"), max_tokens=2000, stream=True), key=key, read=False)
    ok("limit of parallel requests", request(hi, key=key)[0] == 429)
    r.close()
    c.close()
    subprocess.run([*command, "remove", "api-check"], capture_output=True)
    time.sleep(2)
    ok("a removed user is locked out", request(None, "/v1/models", key=key, method="GET")[0] == 401)


chat()
forced_json()
long_prompts()
protocol()
if a.users:
    second_user(a.users.split())
print("failures:", failures)
sys.exit(failures > 0)
