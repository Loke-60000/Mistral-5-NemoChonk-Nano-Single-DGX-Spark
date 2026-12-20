# Benchmarks

All numbers come from one DGX Spark (GB10). The baseline is the davidkinnes/TensorFold `feat/mistral5` branch at
`152b6032a8` with its default settings. The recipe column is this repository's image with its defaults, a 1048576-token
context, 16 slots and a 4194304-token KV page pool. Every run had the GPU clock capped at 2200 MHz with
`sudo nvidia-smi -lgc 300,2200`. Without the cap, decode is the same and prefill pauses to stay under 70 W, which makes
it 11-39% slower.

## Decode

Aggregate tokens per second, 512 generated tokens per stream, high reasoning effort.

| Streams | Temperature | Baseline | Recipe | Change |
|---|---|---|---|---|
| 1 | 1.0 | 32.4 | 54.2 | +67% |
| 1 | 0 | 31.1 | 52.1 | +68% |
| 2 | 1.0 | 56.7 | 84.2 | +49% |
| 2 | 0 | 57.4 | 85.0 | +48% |
| 3 | 1.0 | 72.9 | 107.0 | +47% |
| 3 | 0 | 72.7 | 110.2 | +52% |
| 4 | 1.0 | 85.5 | 130.5 | +53% |
| 4 | 0 | 86.4 | 133.4 | +54% |
| 8 | 1.0 | 116.4 | 170.3 | +46% |
| 8 | 0 | 120.0 | 198.5 | +65% |

Each round drafts up to three tokens per stream with the MTP head and verifies them in the same base forward. The
depth of each round follows the acceptance of the last rounds. Sampled requests keep the exact output distribution
through rejection sampling. About half of the drafts are accepted in this bench. Sampled decode moves by up to 10%
from run to run with the same drafts and acceptances.

From 8 streams on the engine decodes one token per stream per step, as the baseline does, and the gain comes from
the kernels. 16 streams decode at 289.0 tok/s greedy and 228.5 tok/s sampled. An hour of 16 streams without a pause
keeps the GPU at 51-67 W and the hottest ACPI zone at 79-87 °C.

## Prefill

Cold prompt, tokens per second, median of six runs, each on a fresh start. Right after a long decode run the
GB10 is warmer and the same prompts read 2-9% lower.

| Prompt | Baseline | Recipe | Change |
|---|---|---|---|
| 2.3K tokens | 2168 | 4746 | +119% |
| 9.7K tokens | 2424 | 5554 | +129% |
| 38K tokens | 2468 | 5490 | +122% |

Past 2048 tokens the recipe attends the positions the model's DSA indexer picks, and the stock engine attends the
last 2048. The indexer costs 2% of the prefill speed at 2.3K tokens and 7% at 38K tokens.

## Long prompts

Each run is one greedy request. The prompt is cold filler text that ends with the prose prompt, and the reply is
512 tokens. The table shows the mean of two runs, each on a fresh start.

| Prompt | First token | Decode |
|---|---|---|
| 44 tokens | 0.14 s | 54.4 tok/s |
| 32K tokens | 5.8 s | 50.3 tok/s |
| 128K tokens | 26.5 s | 49.1 tok/s |
| 508K tokens | 155.2 s | 45.0 tok/s |
| 1.03M tokens | 445.0 s | 39.1 tok/s |

The 508K-token prompt reads at 3,270 tok/s and the 1.03M-token prompt at 2,320 tok/s, slower than the shorter
prompts, because the indexer scores every earlier position for each new token. Decode at 1.03M tokens is 28% slower
than after a short prompt, because attention reads 2048 positions at any length and only the indexer pass grows. The
peaks in this window were 66 W on the GPU and 85 °C on the hottest ACPI zone.

## Quality

GSM8K, the first 60 test problems, low reasoning effort, 4 requests at a time:

| Engine | Temperature | Correct | Mean reply tokens |
|---|---|---|---|
| Baseline | 0 | 59/60 | 279 |
| Recipe | 0 | 59/60 | 145 |

The baseline ignores `reasoning_effort` on the first turn and reasons at its default effort, so its replies are
twice as long. The recipe keeps the FP8 weight format of the baseline. Running every weight group in BF16
(`M5_BF16=all`) also scores 59/60.

## Reproduce

```sh
bin/nemochonk bench --streams 1,2,3,4,8,16 --temps 1,0 --prefill 3000,12600,50000
bin/nemochonk bench --streams "" --context 0,42000,166000,660000,1340000
python3 -I bench/gsm8k.py
```

The bench writes JSON lines to `bench-runs.jsonl`. Each line also carries the peak GPU power, GPU temperature and
hottest ACPI zone of its run, sampled once a second. The prefill and context sizes are requested sizes; the reply
reports the real prompt length. Greedy replies are the same from run to run, also after long prompts.
