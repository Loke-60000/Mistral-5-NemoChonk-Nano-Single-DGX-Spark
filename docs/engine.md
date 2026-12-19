# Engine

The image runs TensorFold's standalone Mistral 5 server, `m5-server`. It is built from davidkinnes/TensorFold
`feat/mistral5` at `152b6032a8` with the 70 patches in `patches/` applied in order. The patches change only the
Mistral 5 server and its CUDA kernels.

## Weights

The routed experts run in the checkpoint's MXFP4 format. The other linear layers and the LM head are BF16 in the
checkpoint, and the engine converts them to FP8 with one scale per row at load, as upstream TensorFold does.
`M5_BF16` keeps chosen weight groups in BF16. With every group in BF16 the GSM8K result is the same, see
[benchmarks.md](benchmarks.md).

## Decode

- **MTP drafting.** The model's MTP head drafts up to three tokens per round and the base model verifies them in
  the same forward pass. Each round picks its depth from the acceptance of the last rounds, and up to four streams
  draft together. Greedy replies are the same as without drafting. Sampled replies use rejection sampling, so they
  keep the exact output distribution.
- **Draft vocabulary.** Drafting reads 32768 of the 262144 LM-head rows. Verification reads all of them.
- **Zero activations skipped in the expert down projection.** After the clamped ReLU² about 86% of the expert
  activations are exactly zero. The down-projection weights are stored transposed, converted in place at start
  with no extra memory, so the decode kernel skips the whole weight row of every zero activation. Decode went from
  49.0 to 52.5 tok/s at one stream and from 173.7 to 193.0 tok/s at eight streams.
- **GEMVs.** The FP8 GEMVs read each weight row once for up to 16 rows, with two weight rows per warp from 8 rows
  up. The LM-head argmax reads the head once for up to 16 rows. Each picked expert is read once per batch.
- **Launches.** Every decode kernel uses programmatic dependent launch. The draft steps and the first layer run as
  their own CUDA graphs, so the GPU does not wait while the next graph is submitted. The GPU is idle less than 2%
  of a one-stream decode.

## Prefill

- **Chunks.** Prompts run in 16384-token chunks, so each chunk reads the routed expert weights once.
- **Expert GEMMs.** Tensor-core MXFP4 kernels read each weight row in 128-byte pieces and prefetch it into L2 a few
  stages ahead. GB10 serves 32-byte pieces at about 125 GB/s, half its bandwidth.
- **Overlap.** The routed experts run on a second stream beside the mixer layers.
- **Fewer passes.** The FP8 dequant and quantize steps run inside the ReLU², residual and norm kernels. The routed
  expert output is added inside the next residual write, and the wide residual streams are stored every other
  pass.
- **Attention and recurrence.** The sparse MQA kernel computes each score once and converts each FP8 K/V row once.
  The GDP recurrence adds its sums in registers.
- **Fixed order.** Expert outputs are summed in a fixed order instead of with atomics, so a prompt gives the same
  output on every run.

Prefill went from 2437 to 5046 tok/s at 2.3K tokens and from 2595 to 6218 tok/s at 38K tokens.

## Start-up

The weight shards are read with O_DIRECT in file order, 256 MB per read, and the next group is read while the
current one is copied to the GPU. One throwaway 4096-token prefill at start warms the kernels, which halves the
time of the first request. `bin/nemochonk start` returns after about 15 seconds.

## Fixes

- `reasoning_effort` is applied on the first turn, so `low` replies are about half as long.
- The request `seed` is applied when sampling.

## Switches

The server reads these environment variables at start. The image sets `M5_DRAFT_VOCAB`, and `bin/nemochonk start`
passes `M5_MTP_DEPTH` and `M5_MTP_SEQS` from the config.

| Variable | Values | Default | Meaning |
|---|---|---|---|
| `M5_MTP_DEPTH` | 1 to 3 | 3 | Most tokens drafted per MTP round. Each round picks its depth from the acceptance of the last rounds; 1 always drafts one token. |
| `M5_MTP_SEQS` | 1 to 4 | 4 | Most streams that draft in one round |
| `M5_DRAFT_VOCAB` | path | none in the engine, set in the image | Little-endian u32 token ids. Drafting reads only these LM-head rows; verification reads the full head. |
| `M5_MTP` | 0 or 1 | 1 | 0 turns MTP drafting off |
| `M5_PDL` | 0 or 1 | 1 | 0 launches every kernel without programmatic dependent launch. Prefill chunks of 32 rows or more never use it. |
| `M5_MOE_OVERLAP` | 0 or 1 | 1 | 0 keeps the routed experts on the main stream during prefill |
| `M5_W2_SPARSE` | 0 or 1 | 1 | 0 keeps the expert down projection in the checkpoint layout and turns off the zero-activation skip |
| `M5_BF16` | `scaled`, `gdp`, `latent`, `mtp`, `all`, comma-separated | none | Keeps these weight groups in BF16 instead of FP8 |

## Draft vocabulary

`assets/draft-vocab-32768.bin` holds 32768 token ids. They are ids 0 to 999 plus the most frequent ids in a mix of model
replies (50%), code (20%), English Wikipedia (20%) and other Wikipedia languages (10%).
`tools/build_draft_vocab.py` rebuilds it from a tokenizer and those text files. A draft can only propose a token
from this list. The base model still verifies every token against the full vocabulary, so the output does not
change.
