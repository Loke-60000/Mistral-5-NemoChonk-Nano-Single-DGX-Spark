![NemoChonk Nano on one DGX Spark](docs/assets/banner.jpg)

# NemoChonk Nano on one DGX Spark

This recipe serves [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one DGX Spark
with a patched TensorFold engine.

![The server uses about 89 GB of the Spark's 128 GB, with 7B active parameters, 1M context per request and 16 requests at once](docs/assets/overview.jpg)

Supported features:

- MTP speculative decoding for up to 4 streams, with greedy output identical to plain decoding
- Exact sampling through rejection sampling, with request seeds
- 1048576-token context per request, the model's full context, and 16 requests at once that share one KV page pool
- MXFP4 experts that skip zero activations during decode
- OpenAI chat API with streaming and `reasoning_effort`
- A second model id with the cyber refusal directions removed, picked per request

![Choose NemoChonk or NemoChonk-Cyber per request, both are available at the same time](docs/assets/ids.jpg)

Both model ids run at the same time on the same weights. Requests for `NemoChonk-Nano-95B-A7B-Preview` and
`NemoChonk-Nano-95B-A7B-Preview-cyber` share one batch, so the second id costs no extra slots.

## Getting started

You need one DGX Spark with Docker and the NVIDIA container runtime, and about 89 GB of free GPU memory.

```sh
git clone https://github.com/Loke-60000/Mistral-5-NemoChonk-Nano-Single-DGX-Spark.git
cd Mistral-5-NemoChonk-Nano-Single-DGX-Spark
./install.sh
```

`install.sh` downloads the checkpoint (59 GB) to `~/models/NemoChonk-Nano-95B-A7B-Preview`, builds the image and starts
the server. It also downloads the cyber directions, which add the `-cyber` model id; `--no-cyber` skips them. Run again,
it skips the steps that are done. `--clock-cap` caps the GPU clock at every boot with a systemd unit. See
[running](docs/running.md) for the manual steps.

The server answers on port 8899 about 15 seconds after the start:

```sh
curl -s localhost:8899/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "NemoChonk-Nano-95B-A7B-Preview",
  "reasoning_effort": "low",
  "messages": [{"role": "user", "content": "Write a haiku about memory bandwidth."}]
}'
```

See [running](docs/running.md) for the settings and the other commands.

## Performance

All numbers come from one DGX Spark with the GPU clock capped at 2200 MHz, greedy decoding, 512 tokens per stream
and high reasoning effort. Prefill is a cold prompt. See [benchmarks](docs/benchmarks.md) for the sampled numbers
and how to run the bench.

### Speed

![Decode 51.4 to 190.2 tok/s and prefill 4,746 to 5,554 tok/s, 1.5 to 2.3 times the stock engine](docs/assets/speed.jpg)

Decode goes from 51.4 tok/s with one stream to 190.2 tok/s with eight, 1.5 to 1.7 times as fast as the stock engine,
and 16 streams decode at 258.8 tok/s. Up to four streams, the MTP head drafts tokens that the base model verifies in
the same forward pass. Prefill runs at 4,746 to 5,554 tok/s, 2.2 to 2.3 times as fast, so a 38K-token prompt is read
in about 7 seconds.

The stock engine is davidkinnes/TensorFold `feat/mistral5` at `152b6032a8` with its default settings, on the same
Spark, with the same weights and clock cap. See [engine](docs/engine.md) for what the 101 patches in `patches/` change.

### Speed per request

![Each request decodes at 51 tok/s alone and 16 tok/s with 16 at once](docs/assets/streams.jpg)

One request alone decodes at 51 tok/s. With four requests at once each one still gets about 32 tok/s, and with 16
about 16 tok/s.

### Long prompts

![First token after 6 s at 32K tokens, 27 s at 128K, 155 s at 508K and 445 s at 1.03M, decode 39 to 54 tok/s](docs/assets/context.jpg)

A 128K-token prompt gets its first token after 27 seconds, a 508K-token prompt after 155 seconds and a 1.03M-token
prompt after 445 seconds. Decode after the prompt goes from 54.4 tok/s to 39.1 tok/s at 1.03M tokens. Past 2048
tokens attention reads just the 2048 positions that the model's DSA indexer picks, so only the indexer pass over the
earlier positions grows with the prompt.

### Quality

![59 of 60 GSM8K problems on both engines, with replies 48% shorter](docs/assets/quality.jpg)

Both engines solve 59 of the first 60 GSM8K problems. The replies are 48% shorter because the recipe applies
`reasoning_effort` on the first turn, which the stock engine ignores. Like the stock engine, the recipe converts
the BF16 trunk to FP8 at load and keeps the experts in MXFP4.

## Credits

- [TensorFold](https://github.com/ashhart/TensorFold) by ashhart, with Mistral 5 support from
  [davidkinnes/TensorFold](https://github.com/davidkinnes/TensorFold) `feat/mistral5`
- [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI
- The Mistral 5 Nano icon by [Mistral AI](https://mistral.ai), in the model ids image with a visor added for the
  `-cyber` id

## License

The recipe and the patches are under Apache-2.0, like TensorFold. The model weights keep their own license, see the
[model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
