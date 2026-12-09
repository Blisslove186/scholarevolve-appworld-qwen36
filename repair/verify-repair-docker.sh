#!/usr/bin/env bash
# Recheck the installed environment on .124 in disposable CPU-only AppWorld instances.
set -euo pipefail
umask 077
base=/public/trb/scholarevolve-appworld-qwen36-3190449
repair="$base/repairs/appworld-dependencies-v1"
mode=${1:-repaired}
case "$mode" in
    repaired) python="$repair/env-appworld/bin/python" ;;
    original) python="$base/env-appworld/bin/python" ;;
    *) echo 'Expected repaired or original' >&2; exit 2 ;;
esac

mkdir -p "$repair/verification/rechecks"
out=$(mktemp -d "$repair/verification/rechecks/$mode.XXXXXXXX")
docker run --rm --pull never --read-only --network none --cap-drop ALL \
    --security-opt no-new-privileges --user "$(id -u):$(id -g)" --cpus 1 --memory 4g \
    -e HOME=/tmp -e APPWORLD_CACHE=/tmp/cache -e XDG_CACHE_HOME=/tmp/xdg \
    -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONDONTWRITEBYTECODE=1 \
    --tmpfs /tmp:rw,exec,size=1g -v "$base:$base:ro" -v "$out:$out:rw" --workdir /tmp \
    --entrypoint "$python" "$(cat "$base/logs/docker-image-id.txt")" \
    -B "$repair/verify_appworld_repair.py" --data "$base/appworld-data/data" \
    --environment "$mode" --receipt "$out/controls.json"
printf 'Saved %s\n' "$out/controls.json"
