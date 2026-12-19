![NemoChonk Nano on one DGX Spark](docs/assets/banner.jpg)

# NemoChonk Nano on one DGX Spark

This recipe serves [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one DGX Spark
with a patched TensorFold engine.

![The server uses about 79 GB of the Spark's 128 GB, with 7B active parameters, 512K context per request and 8 requests at once](docs/assets/overview.jpg)

Supported features:

- MTP speculative decoding for up to 4 streams, with greedy output identical to plain decoding
- Exact sampling through rejection sampling, with request seeds
- 524288-token context per request, 8 requests at once
- MXFP4 experts that skip zero activations during decode
- OpenAI chat API with streaming and `reasoning_effort`

## Getting started

You need one DGX Spark with Docker and the NVIDIA container runtime, and about 79 GB of free GPU memory.

```sh
git clone https://github.com/Loke-60000/Mistral-5-NemoChonk-Nano-Single-DGX-Spark.git
cd Mistral-5-NemoChonk-Nano-Single-DGX-Spark
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
bin/nemochonk image
bin/nemochonk start
```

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

All numbers come from one DGX Spark with greedy decoding, 512 tokens per stream and high reasoning effort. Prefill
is a cold prompt. See [benchmarks](docs/benchmarks.md) for the sampled numbers and how to run the bench.

### Speed

![Decode from 53.1 tok/s at one stream to 198.5 tok/s at eight, prefill 5,046 to 6,218 tok/s](docs/assets/speed.jpg)

Decode goes from 53.1 tok/s with one stream to 198.5 tok/s with eight. Up to four streams, the MTP head drafts
tokens that the base model verifies in the same forward pass. Prefill runs at 5,046 to 6,218 tok/s, so a 38K-token
prompt is read in about 6 seconds.

### Speed per request

![Each request decodes at 53 tok/s alone and 25 tok/s with eight at once](docs/assets/streams.jpg)

One request alone decodes at 53 tok/s. With eight requests at once each one still gets about 25 tok/s.

### Against the stock engine

![The recipe decodes 1.5 to 1.7 times and prefills 2.1 to 2.4 times as fast as the stock engine](docs/assets/stock.jpg)

The stock engine is davidkinnes/TensorFold `feat/mistral5` at `152b6032a8` with its default settings, on the same
Spark and the same weights. The recipe decodes 1.5 to 1.7 times as fast and prefills 2.1 to 2.4 times as fast. See
[engine](docs/engine.md) for what the 70 patches in `patches/` change.

### Quality

![59 of 60 GSM8K problems on both engines, with replies 48% shorter](docs/assets/quality.jpg)

Both engines solve 59 of the first 60 GSM8K problems. The replies are 48% shorter because the recipe applies
`reasoning_effort` on the first turn, which the stock engine ignores. Like the stock engine, the recipe converts
the BF16 trunk to FP8 at load and keeps the experts in MXFP4.

## Credits

- [TensorFold](https://github.com/ashhart/TensorFold) by ashhart, with Mistral 5 support from
  [davidkinnes/TensorFold](https://github.com/davidkinnes/TensorFold) `feat/mistral5`
- [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI

## License

The recipe and the patches are under Apache-2.0, like TensorFold. The model weights keep their own license, see the
[model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
