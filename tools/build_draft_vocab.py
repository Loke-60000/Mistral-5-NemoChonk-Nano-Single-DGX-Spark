#!/usr/bin/env python3
"""Builds the draft vocabulary: ids 0-999 plus the most frequent ids in a weighted text mix, as sorted LE u32.

build_draft_vocab.py tekken.json corpus.jsonl background.jsonl holdout.json out_prefix K1,K2,...

corpus.jsonl holds model replies ({"text": ...}); background.jsonl holds {"src": "code" | "wiki-<lang>", "text": ...}.
Score = 0.5 model replies + 0.2 code + 0.2 English Wikipedia + 0.1 split over the other Wikipedia languages.
holdout.json maps a name to a text; the coverage of each is printed per K.
"""

import collections
import json
import struct
import sys

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def main():
    tekken, corpus, background, holdout, prefix, ks = sys.argv[1:7]
    tok = MistralTokenizer.from_file(tekken).instruct_tokenizer.tokenizer

    def enc(text):
        return tok.encode(text, bos=False, eos=False)

    by_src = collections.defaultdict(collections.Counter)
    for path in (corpus, background):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                by_src[row.get("src", "model")].update(enc(row["text"]))
    others = [s for s in by_src if s.startswith("wiki-") and s != "wiki-en"]
    weight = {"model": 0.5, "code": 0.2, "wiki-en": 0.2, **{s: 0.1 / len(others) for s in others}}

    score = collections.Counter()
    for src, counts in by_src.items():
        total = sum(counts.values())
        for i, n in counts.items():
            score[i] += weight[src] * n / total

    with open(holdout) as f:
        held = {name: enc(text) for name, text in json.load(f).items()}
    ranked = [i for i, _ in score.most_common() if i >= 1000]
    for k in (int(x) for x in ks.split(",")):
        keep = set(range(1000)) | set(ranked[: k - 1000])
        ids = sorted(keep)
        with open(f"{prefix}{k}.bin", "wb") as f:
            f.write(struct.pack(f"<{len(ids)}I", *ids))
        hit = sum(sum(i in keep for i in v) for v in held.values())
        size = sum(len(v) for v in held.values())
        print(k, len(ids), f"holdout coverage {hit / size:.4f}")


if __name__ == "__main__":
    main()
