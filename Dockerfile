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

# JPEG and WebP decoders for image input, at the releases the engine checks for (PNG needs none).
ARG LIBJPEG_TURBO=3.1.4.1
ARG LIBWEBP=1.6.0
RUN mkdir -p /opt/nemochonk /tmp/dec && cd /tmp/dec \
 && curl -fsSL -o jpeg.tar.gz https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO}/libjpeg-turbo-${LIBJPEG_TURBO}.tar.gz \
 && curl -fsSL -o webp.tar.gz https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP}.tar.gz \
 && echo "ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022  jpeg.tar.gz" | sha256sum -c - \
 && echo "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564  webp.tar.gz" | sha256sum -c - \
 && tar -xzf jpeg.tar.gz && tar -xzf webp.tar.gz \
 && cmake -S libjpeg-turbo-${LIBJPEG_TURBO} -B jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_STATIC=0 >/dev/null \
 && cmake --build jpeg -j 4 --target turbojpeg \
 && cmake -S libwebp-${LIBWEBP} -B webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON >/dev/null \
 && cmake --build webp -j 4 --target webpdecoder \
 && cp -L jpeg/libturbojpeg.so.0 webp/libwebpdecoder.so.3 /opt/nemochonk/ && rm -rf /tmp/dec

RUN mkdir -p /opt/nemochonk \
 && ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache /opt/zig-aarch64-linux-${ZIG_VERSION}/zig build-exe -O ReleaseFast -lc \
      --dep tekken --dep copy_index --dep picture -Mroot=zig/src/families/mistral5/server.zig \
      -Mtekken=zig/src/core/tokenizer/tekken.zig -Mcopy_index=zig/src/core/copy_index.zig \
      --dep sys -Mpicture=zig/src/core/picture/picture.zig -Msys=zig/src/platform/sys.zig \
      -femit-bin=/opt/nemochonk/m5-server \
 && nvcc -arch=sm_121a --cubin -O3 -o /opt/nemochonk/mistral5_ops.cubin zig/kernels/cuda/mistral5_ops.cu \
 && cp LICENSE /opt/nemochonk/ && rm -rf /tmp/zig-cache /src

COPY assets/draft-vocab-32768.bin /opt/nemochonk/
ENV M5_DRAFT_VOCAB=/opt/nemochonk/draft-vocab-32768.bin
WORKDIR /opt/nemochonk
ENTRYPOINT ["/opt/nemochonk/m5-server"]
