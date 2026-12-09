#!/usr/bin/env bash
set -euo pipefail
umask 077

base=/public/trb/scholarevolve-appworld-qwen36-3190449
port="$1"
original="$base/runs/initial-qwen36"
expanded="$base/runs/expanded-qwen36"
python="$base/env-appworld/bin/python"
world="$base/appworld-data"
appworld_python="$base/inputs/appworld-python"
attempt="$(date +%s)-$$"

cd "$base/src"
for stage in normal challenge; do
    "$python" -B expansion_run.py "$stage" \
        --original-run-root "$original" --run-root "$expanded" \
        --appworld-root "$world" --appworld-python "$appworld_python" --port "$port" \
        >"$base/logs/expanded-$stage-$attempt.log" 2>&1
done

"$python" -B expansion_collect.py --original-run-root "$original" --run-root "$expanded" \
    >"$base/logs/expanded-collection-$attempt.log" 2>&1
