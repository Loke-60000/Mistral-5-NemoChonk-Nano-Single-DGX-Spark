#!/usr/bin/env bash
# install.sh: set up NemoChonk Nano on this DGX Spark and start the server.
#   ./install.sh [--no-cyber] [--clock-cap]
# Downloads the checkpoint to MODEL_DIR, builds the image, checks that containers see the GPU and (re)starts the
# server. Steps that are already done are skipped, so running it again after a `git pull` rebuilds and restarts.
#   --no-cyber   skip the cyber directions and serve the base model id only (sets CYBER_DIRECTIONS empty)
#   --clock-cap  install a systemd unit that caps the GPU clock at GPU_CLOCK_CAP_MHZ at every boot (needs sudo)
set -euo pipefail

here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
set -a
# shellcheck source=config/recipe.env
source "$here/config/recipe.env"
user_env=$HOME/.config/nemochonk.env
# shellcheck source=/dev/null
[[ -f $user_env ]] && source "$user_env"
set +a

MODEL_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
CYBER_REPO=Loke-60000/NemoChonk-Nano-95B-A7B-abliterated-directions
# Used when the host has no `hf` command.
HF_IMAGE=python:3.13.13-slim
HF_HUB_VERSION=2.8.0

die() { echo "install: $*" >&2; exit 1; }
step() { echo "==> $*"; }

want_cyber=true
want_cap=false
for arg in "$@"; do
  case $arg in
    --no-cyber) want_cyber=false ;;
    --clock-cap) want_cap=true ;;
    *) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done

# hf download <dir> <repo> [files...]: the host's hf, or a throwaway container with huggingface_hub.
hf_download() {
  local dir=$1
  shift
  mkdir -p "$dir"
  if command -v hf >/dev/null; then
    hf download "$@" --local-dir "$dir"
  else
    docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN -v "$dir:/out" "$HF_IMAGE" sh -c \
      "pip install -q --user --no-cache-dir --no-warn-script-location huggingface_hub==$HF_HUB_VERSION &&
       /tmp/.local/bin/hf download $* --local-dir /out"
  fi
}

# Sets KEY=VALUE in ~/.config/nemochonk.env, replacing an earlier line for KEY.
set_user_env() {
  mkdir -p "$(dirname "$user_env")"
  touch "$user_env"
  sed -i "/^$1=/d" "$user_env"
  echo "$1=$2" >> "$user_env"
}

checkpoint_complete() {
  local index=$MODEL_DIR/consolidated.safetensors.index.json
  [[ -f $index && -f $MODEL_DIR/params.json && -f $MODEL_DIR/tekken.json ]] || return 1
  python3 -I -c 'import json, os, sys
d = sys.argv[1]
shards = set(json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"].values())
ok = all(os.path.isfile(os.path.join(d, s)) and os.path.getsize(os.path.join(d, s)) > 0 for s in shards)
sys.exit(0 if ok else 1)' "$MODEL_DIR"
}

step "checking Docker and the GPU"
command -v docker >/dev/null || die "docker not found; DGX OS ships it, otherwise install Docker and the NVIDIA container toolkit"
docker info >/dev/null 2>&1 || die "cannot talk to the Docker daemon; add $USER to the docker group and log in again"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found; this recipe needs the NVIDIA driver"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[[ $gpu == *GB10* ]] || echo "install: GPU is '$gpu', not GB10; the recipe is built and tested for DGX Spark only" >&2

if checkpoint_complete; then
  step "checkpoint already in $MODEL_DIR"
else
  parent=$(dirname "$MODEL_DIR")
  while [[ ! -d $parent ]]; do parent=$(dirname "$parent"); done   # a fresh machine has no ~/models yet
  free_gb=$(df -BG --output=avail "$parent" | tail -1 | tr -dc 0-9)
  (( ${free_gb:-0} >= 65 )) || die "the checkpoint needs about 60 GB; only ${free_gb:-0} GB free under $parent"
  step "downloading $MODEL_REPO to $MODEL_DIR (59 GB)"
  hf_download "$MODEL_DIR" "$MODEL_REPO"
  checkpoint_complete || die "checkpoint in $MODEL_DIR is incomplete after the download; run install.sh again"
fi

if ! $want_cyber; then
  set_user_env CYBER_DIRECTIONS ""
  CYBER_DIRECTIONS=
elif [[ -z $CYBER_DIRECTIONS ]]; then
  step "CYBER_DIRECTIONS is empty in $user_env; serving the base model id only (delete that line for the -cyber id)"
elif [[ -f $CYBER_DIRECTIONS ]]; then
  step "cyber directions already in $CYBER_DIRECTIONS"
else
  step "downloading the cyber directions to $CYBER_DIRECTIONS"
  hf_download "$(dirname "$CYBER_DIRECTIONS")" "$CYBER_REPO" cyber_directions.safetensors
  [[ -f $CYBER_DIRECTIONS ]] || die "the download did not write $CYBER_DIRECTIONS; check that the path ends in cyber_directions.safetensors"
fi

if $want_cap; then
  step "installing nemochonk-clock-cap.service (sudo)"
  sudo tee /etc/systemd/system/nemochonk-clock-cap.service >/dev/null <<EOF
[Unit]
Description=Cap the GB10 GPU clock at ${GPU_CLOCK_CAP_MHZ} MHz (NVIDIA's workaround for power-offs near 90 W)

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$(command -v nvidia-smi) -lgc 300,${GPU_CLOCK_CAP_MHZ}
ExecStop=$(command -v nvidia-smi) -rgc

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now nemochonk-clock-cap.service
fi

step "building $IMAGE"
"$here/bin/nemochonk" image

docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE" -L >/dev/null 2>&1 ||
  die "containers cannot see the GPU; install and configure the NVIDIA container toolkit (nvidia-ctk runtime configure --runtime=docker)"

step "starting the server"
"$here/bin/nemochonk" stop
"$here/bin/nemochonk" start

ids=NemoChonk-Nano-95B-A7B-Preview
[[ -n ${CYBER_DIRECTIONS:-} ]] && ids="$ids and NemoChonk-Nano-95B-A7B-Preview-cyber"
cat <<EOF

NemoChonk Nano answers on port $PORT as $ids. Try:
  curl -s localhost:$PORT/v1/chat/completions -H 'content-type: application/json' \\
    -d '{"model": "NemoChonk-Nano-95B-A7B-Preview", "messages": [{"role": "user", "content": "Hello"}]}'
Stop it with bin/nemochonk stop; it restarts with Docker until then.
EOF
