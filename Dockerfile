ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
# The base tag is pinned in BASE_IMAGE above.
# hadolint ignore=DL3006
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
RUN curl -fsSL -o /tmp/zig.tar.xz https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz \
 && echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - \
 && tar -xJf /tmp/zig.tar.xz -C /opt && rm /tmp/zig.tar.xz

ARG TF_REPO=https://github.com/davidkinnes/TensorFold.git
ARG TF_REF=152b6032a873569beff4ec23c98a9cece6e025c4
WORKDIR /src/engine
RUN git init -q && git fetch -q --depth 1 "$TF_REPO" "$TF_REF" && git checkout -q FETCH_HEAD
COPY patches/ /src/patches/
RUN for p in /src/patches/*.patch; do git apply "$p"; done

RUN mkdir -p /opt/nemochonk \
 && ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache /opt/zig-aarch64-linux-${ZIG_VERSION}/zig build-exe -O ReleaseFast -lc \
      --dep tekken --dep copy_index -Mroot=zig/src/families/mistral5/server.zig \
      -Mtekken=zig/src/core/tokenizer/tekken.zig -Mcopy_index=zig/src/core/copy_index.zig \
      -femit-bin=/opt/nemochonk/m5-server \
 && nvcc -arch=sm_121a --cubin -O3 -o /opt/nemochonk/mistral5_ops.cubin zig/kernels/cuda/mistral5_ops.cu \
 && cp LICENSE /opt/nemochonk/ && rm -rf /tmp/zig-cache /src

COPY assets/draft-vocab-32768.bin /opt/nemochonk/
ENV M5_DRAFT_VOCAB=/opt/nemochonk/draft-vocab-32768.bin
WORKDIR /opt/nemochonk
ENTRYPOINT ["/opt/nemochonk/m5-server"]
