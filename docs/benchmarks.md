# Benchmarks

All numbers come from one DGX Spark (GB10). The baseline is the davidkinnes/TensorFold `feat/mistral5` branch at
`152b6032a8` with its default settings. The recipe column is this repository's image.

## Decode

Aggregate tokens per second, 512 generated tokens per stream, high reasoning effort.

| Streams | Temperature | Baseline | Recipe | Change |
|---|---|---|---|---|
| 1 | 1.0 | 31.9 | 55.2 | +73% |
| 1 | 0 | 30.9 | 53.1 | +72% |
| 2 | 1.0 | 58.4 | 84.3 | +44% |
| 2 | 0 | 59.3 | 86.4 | +46% |
| 3 | 1.0 | 75.9 | 111.3 | +47% |
| 3 | 0 | 75.1 | 112.0 | +49% |
| 4 | 1.0 | 88.1 | 131.0 | +49% |
| 4 | 0 | 89.4 | 135.3 | +51% |
| 8 | 1.0 | 119.7 | 173.0 | +45% |
| 8 | 0 | 123.6 | 198.5 | +61% |

Up to 4 streams, each round drafts up to three tokens per stream with the MTP head and verifies them in the same
base forward. The depth of each round follows the acceptance of the last rounds. Sampled requests keep the exact
output distribution through rejection sampling. About half of the drafts are accepted in this bench. At 8 streams
the engine decodes one token per stream per step, as the baseline does; the gain there comes from the kernels.

## Prefill

Cold prompt, tokens per second, median of six runs, each on a fresh start. Right after a long decode run the
GB10 is warmer and the same prompts read 2-9% lower.

| Prompt | Baseline | Recipe | Change |
|---|---|---|---|
| 2.3K tokens | 2437 | 5046 | +107% |
| 9.7K tokens | 2551 | 6095 | +139% |
| 38K tokens | 2595 | 6218 | +140% |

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
bin/nemochonk bench --streams 1,2,3,4,8 --temps 1,0 --prefill 3000,12600,50000
python3 -I bench/gsm8k.py
```

The bench writes JSON lines to `bench-runs.jsonl`. Each line also carries the peak GPU power, GPU temperature and
hottest ACPI zone of its run, sampled once a second. The prefill sizes are requested sizes; the reply reports the
real prompt length. Greedy replies are the same from run to run, also after long prompts.
