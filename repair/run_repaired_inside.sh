#!/usr/bin/env bash
set -euo pipefail
umask 077
base=/public/trb/scholarevolve-appworld-qwen36-3190449
repair="$base/repairs/appworld-dependencies-v1"
cohort="$1"
run="$repair/runs/$cohort"
model="$base/models/Qwen3.6-27B-6a9e13b"
app="$repair/env-appworld/bin/python"
llm="$base/env-vllm/bin/python"
export HOME="$run/cache/home" XDG_CACHE_HOME="$run/cache/xdg"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTHONDONTWRITEBYTECODE=1 APPWORLD_ROOT="$run/world"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$run/logs"
cd "$base/src"
"$app" -B "$repair/rerun_appworld.py" --cohort "$cohort" --check
if [[ "${2:-}" == "--check" ]]; then
  "$app" -B -m scholarevolve evaluate --help >/dev/null
  "$llm" -B -c 'from importlib.metadata import version; assert version("vllm") == "0.27.1+cu129"'
  exit 0
fi
attempt="$(date -u +%Y%m%dT%H%M%S)-$$"
exec >>"$run/logs/driver-$attempt.log" 2>&1
"$llm" -B -c 'from importlib.metadata import version; import torch; assert version("vllm") == "0.27.1+cu129"; assert torch.cuda.device_count() == 2'
"$llm" -m vllm.entrypoints.cli.main serve "$model" \
  --served-model-name Qwen/Qwen3.6-27B --host 127.0.0.1 --port 37495 \
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 262144 \
  --reasoning-parser qwen3 --language-model-only >"$run/logs/vllm-$attempt.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
trap 'exit 143' TERM INT
"$app" - "$pid" <<'PY'
import json, os, sys, time
from urllib.request import urlopen
for _ in range(300):
    os.kill(int(sys.argv[1]),0)
    try:
        with urlopen("http://127.0.0.1:37495/v1/models",timeout=3) as response:
            if any(x["id"]=="Qwen/Qwen3.6-27B" for x in json.load(response)["data"]):
                break
    except OSError:
        pass
    time.sleep(4)
else:
    raise RuntimeError("Pinned vLLM service did not start")
PY
"$app" -B "$repair/rerun_appworld.py" --cohort "$cohort"
