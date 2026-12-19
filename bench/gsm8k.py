#!/usr/bin/env python3
"""Greedy GSM8K check: the first N test problems, 4 at a time, low reasoning effort. Prints accuracy.

python3 -I gsm8k.py [--url http://127.0.0.1:8899] [--n 60]
"""

import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROWS = "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length={n}"


def ask(url, row):
    body = {
        "model": "x",
        "max_tokens": 2048,
        "temperature": 0,
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": row["question"] + "\nEnd with the final answer as: ANSWER: <number>"}],
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
    found = re.findall(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", text)
    want = float(row["answer"].split("####")[-1].strip().replace(",", ""))
    return bool(found) and float(found[-1].replace(",", "")) == want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8899")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    with urllib.request.urlopen(ROWS.format(n=a.n), timeout=60) as r:
        rows = [x["row"] for x in json.load(r)["rows"]]
    with ThreadPoolExecutor(4) as ex:
        ok = list(ex.map(lambda row: ask(a.url, row), rows))
    print(f"gsm8k {sum(ok)}/{len(ok)} = {sum(ok) / len(ok):.3f}")


if __name__ == "__main__":
    main()
