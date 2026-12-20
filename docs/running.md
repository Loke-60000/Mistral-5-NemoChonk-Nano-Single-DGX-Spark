# Running NemoChonk Nano on one DGX Spark

## Requirements

- One DGX Spark (GB10, 128 GB unified memory) with Docker and the NVIDIA container runtime.
- The checkpoint [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  (59 GB on disk).
- For faster prefill, cap the GPU clock at 2200 MHz with `sudo nvidia-smi -lgc 300,2200`. GB10 can power off near
  90 W of GPU draw. Without the cap, the engine pauses briefly between layers during prefill to stay under 70 W,
  which makes prefill 11-39% slower than with the cap. Decode speed is the same either way. The cap does not survive
  a reboot; `./install.sh --clock-cap` installs a systemd unit that sets it at every boot.
- About 88 GB of free GPU memory. The server holds the weights, a 1048576-token KV cache for each of the 4 slots
  and the CUDA graphs. Each slot reserves its full context, so 8 slots need `MAX_SEQ=524288`.

## Start the server

`./install.sh` runs these steps and skips the ones that are done. To run them by hand, use these commands from a
clone of this repository.

1. Download the checkpoint to `MODEL_DIR` (`~/models/NemoChonk-Nano-95B-A7B-Preview` by default):

   ```sh
   hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
   ```

   The `-cyber` model id reads its directions file from `CYBER_DIRECTIONS`:

   ```sh
   hf download Loke-60000/NemoChonk-Nano-95B-A7B-abliterated-directions cyber_directions.safetensors \
     --local-dir ~/models/NemoChonk-Nano-95B-A7B-abliterated-directions
   ```

   To serve the base model id only, set `CYBER_DIRECTIONS=` instead.

   Put local overrides in `~/.config/nemochonk.env`. Any key of `config/recipe.env` can be set there, for example
   `MODEL_DIR=/data/models/NemoChonk-Nano-95B-A7B-Preview`.

2. Build the image. It fetches TensorFold at `TF_REF`, applies `patches/` and compiles the server and the CUDA
   kernels inside `nvcr.io/nvidia/pytorch:26.07-py3`. The first build pulls that base image and takes a few minutes.

   ```sh
   bin/nemochonk image
   ```

3. Start the container. The command returns when the server answers, about 15 seconds after the start.

   ```sh
   bin/nemochonk start
   ```

4. Send a request:

   ```sh
   curl -s localhost:8899/v1/chat/completions -H 'content-type: application/json' -d '{
     "model": "NemoChonk-Nano-95B-A7B-Preview",
     "reasoning_effort": "low",
     "messages": [{"role": "user", "content": "Write a haiku about memory bandwidth."}]
   }'
   ```

The container uses the host network and restarts with Docker unless it was stopped. `bin/nemochonk stop` stops and
removes it.

## API

The server speaks the OpenAI chat API on `PORT` (8899 by default):

- `POST /v1/chat/completions`, with or without `"stream": true`. `reasoning_effort` takes `low`, `high` or `max`.
  The reasoning text comes back in `reasoning_content`. Sampling takes `temperature`, `top_p`, `min_p` and `seed`.
  A request that leaves them out gets the model card's recommended `temperature` 1.0, `top_p` 1.0 and `min_p` 0.005.
  MTP drafting runs for sampled requests only with `top_p` 1.0. `top_k` is ignored.
- `GET /v1/models` lists the model ids and the context length.
- With `CYBER_DIRECTIONS` set, which is the default, a second model id, `NemoChonk-Nano-95B-A7B-Preview-cyber`, serves
  the same weights with the refusal subspace of
  [Loke-60000/NemoChonk-Nano-95B-A7B-abliterated-directions](https://huggingface.co/Loke-60000/NemoChonk-Nano-95B-A7B-abliterated-directions)
  removed. Each request picks its identity through `model`, and both can run in the same batch. Requests on the base id
  give the same output as without the setting.
- `GET /metrics` gives Prometheus counters, including drafted and accepted MTP tokens.

## Other commands

| Command | What it does |
|---|---|
| `bin/nemochonk status` | Container state, running and waiting requests, token and MTP counters |
| `bin/nemochonk logs [-f]` | Server log |
| `bin/nemochonk bench [args]` | Decode and prefill speed against the running server, see [benchmarks.md](benchmarks.md) |

## Settings

| Key | Default | Meaning |
|---|---|---|
| `MAX_SEQ` | 1048576 | Context length per request, in tokens |
| `SLOTS` | 4 | Requests that decode at the same time. More requests wait in a queue. Memory grows with `MAX_SEQ` × `SLOTS`. |
| `PORT` | 8899 | HTTP port |
| `M5_MTP_DEPTH` | 3 | Most tokens the MTP head drafts per round, 1 to 3. Each round picks its depth from the acceptance of the last rounds. |
| `M5_MTP_SEQS` | 4 | Most streams that draft together. With more streams, every stream decodes one token per step. |
| `M5_POWER_LIMIT_W` | 70 | GPU draw the prefill stays under by pausing between layers; 0 turns the pauses off. Below the limit nothing pauses. |
| `CYBER_DIRECTIONS` | `~/models/NemoChonk-Nano-95B-A7B-abliterated-directions/cyber_directions.safetensors` | Path of the directions file for the `-cyber` model id; empty serves the base id only |

The defaults are the fastest values measured on a GB10.
