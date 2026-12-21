#!/usr/bin/env bash
# The configurator (frontend/configurator.py) on Linux, run in the serving image: its estimates of the context and the
# memory come from the engine library, which is in the image only (with Python alone the page works, without them).
#   scripts/configurator.sh            # opens the page in the browser (xdg-open or wslview), else prints its address
#   scripts/configurator.sh --no-open  # prints the address only
# The code is this checkout's (mounted read-only); the image gives the Python packages, the engine libraries and the
# GPU's memory (NVML: the GPU is attached, nothing is allocated on it). The settings are config/qjet.toml and the
# weights hf/, as `scripts/serve.sh` uses them (seen as /config and /hf in the container). Host networking, so that the
# page is on 127.0.0.1 of this machine and sees the server's port. Ctrl-C stops it.
set -euo pipefail
cd "$(dirname "$0")/.."

open=1
for a in "$@"; do
  case "$a" in
    --no-open) open=0 ;;
    *) echo "usage: $0 [--no-open]" >&2; exit 2 ;;
  esac
done

image=$(docker compose config --images serve)
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker compose pull serve
fi
mkdir -p config
[ -e hf ] || mkdir hf

open_page() {
  if [ "$open" = 1 ]; then
    for opener in xdg-open wslview; do
      if command -v "$opener" >/dev/null; then
        "$opener" "$1" >/dev/null 2>&1 &
        return
      fi
    done
  fi
}

# HOST and PORT of the image (the server's) and HF_HUB_OFFLINE (downloads are the configurator's job) are emptied:
# an empty variable counts as unset.
docker run --rm -i --init --network host --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD:/work:ro" -v "$PWD/config:/config" -v "$PWD/hf:/hf" \
  -e QJET_CONFIG=/config/qjet.toml -e HOST= -e PORT= -e HF_HUB_OFFLINE= -e PYTHONDONTWRITEBYTECODE=1 \
  "$image" python frontend/configurator.py |
  while IFS= read -r line; do
    url=$(printf '%s' "$line" | sed -n 's/^{"url": "\(.*\)"}$/\1/p')
    if [ -n "$url" ]; then
      echo "the configurator: $url (Ctrl-C stops it)"
      open_page "$url"
    else
      printf '%s\n' "$line"
    fi
  done
