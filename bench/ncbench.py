#!/usr/bin/env python3
"""NemoChonk Nano server bench: decode at N streams and cold prefill. JSON lines out.

python3 -I ncbench.py [--label NAME] [--out runs.jsonl] [--streams 1,2,4,8] [--temps 1,0] [--prefill 3000,12600]
"""

import argparse
import concurrent.futures as cf
import json
import random
import re
import statistics
import time
import urllib.request

PROMPTS = {
    "prose": "Write a long, vivid short story about a lighthouse keeper who finds a message in a bottle from the "
    "future.",
    "essay": "Explain, in flowing essay form, why the Roman Republic collapsed, covering the Gracchi, Marius, Sulla "
    "and Caesar.",
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests.",
    "code2": "Write a TypeScript Express REST API for a todo app with validation, error handling and an in-memory "
    "store.",
}


def post(url, path, body, timeout=1800):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def metrics(url):
    out = {}
    with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
        for line in r.read().decode().splitlines():
            m = re.match(r"tensorfold:(mtp_drafted_total|mtp_accepted_total|decode_rounds_total)\s+(\d+)", line)
            if m:
                out[m.group(1)] = int(m.group(2))
    return out


def stream_chat(url, prompt, tokens, temp, seed, effort):
    body = {
        "model": "x",
        "stream": True,
        "max_tokens": tokens,
        "temperature": temp,
        "top_p": 1.0,
        "min_p": 0.005 if temp > 0 else 0.0,
        "seed": seed,
        "reasoning_effort": effort,
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.monotonic()
    first = last = None
    n = 0
    text = []
    with post(url, "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                n = ev["usage"].get("completion_tokens", n)
            ch = ev.get("choices") or []
            d = (ch[0].get("delta") or {}) if ch else {}
            if d.get("content") or d.get("reasoning_content"):
                text.append(d.get("reasoning_content") or d.get("content"))
                now = time.monotonic()
                first = first or now
                last = now
    return {
        "ttft": (first or t0) - t0,
        "tokens": n,
        "tps": (n - 1) / (last - first) if first and last and last > first else 0.0,
        "text": "".join(text),
    }


def decode(url, streams, tokens, temp, effort):
    names = list(PROMPTS)
    m0 = metrics(url)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(streams) as ex:
        futs = [
            ex.submit(stream_chat, url, PROMPTS[names[i % len(names)]], tokens, temp, 1000 + i, effort)
            for i in range(streams)
        ]
        res = [f.result() for f in futs]
    wall = time.monotonic() - t0
    m1 = metrics(url)
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    total = sum(r["tokens"] for r in res)
    return {
        "streams": streams,
        "per_stream_tps": statistics.median(r["tps"] for r in res),
        "aggregate_tps": sum(r["tps"] for r in res),
        "wall_tps": total / wall,
        "drafted": d.get("mtp_drafted_total", 0),
        "accepted": d.get("mtp_accepted_total", 0),
        "rounds": d.get("decode_rounds_total", 0),
        "tokens": total,
        "temp": temp,
    }


def prefill(url, n_tokens, seed):
    rng = random.Random(seed)
    words = "alpha beta gamma delta river mountain cloud engine paper window orange silver quiet".split()
    # ~1.3 tokens a word for this list; a fresh seed keeps the prefix cache cold.
    text = " ".join(rng.choice(words) for _ in range(int(n_tokens / 1.3)))
    body = {"model": "x", "max_tokens": 1, "temperature": 0, "messages": [{"role": "user", "content": text}]}
    t0 = time.monotonic()
    with post(url, "/v1/chat/completions", body) as r:
        out = json.loads(r.read())
    dt = time.monotonic() - t0
    p = out["usage"]["prompt_tokens"]
    return {"prefill_tokens": p, "seconds": dt, "prefill_tps": p / dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8899")
    ap.add_argument("--label", default="bench")
    ap.add_argument("--out", default="bench-runs.jsonl")
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--temps", default="1,0")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--prefill", default="")
    a = ap.parse_args()
    stream_chat(a.url, "Say hi.", 16, 0.0, 1, "low")  # warm
    with open(a.out, "a") as f:

        def emit(kind, r):
            r.update(label=a.label, kind=kind)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps(r), flush=True)

        for t in [float(x) for x in a.temps.split(",") if x]:
            for s in [int(x) for x in a.streams.split(",") if x]:
                emit("decode", decode(a.url, s, a.tokens, t, a.effort))
        for i, n in enumerate(int(x) for x in a.prefill.split(",") if x):
            emit("prefill", prefill(a.url, n, int(time.time()) + i))


if __name__ == "__main__":
    main()
