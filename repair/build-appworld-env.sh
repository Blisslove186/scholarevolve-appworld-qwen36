#!/usr/bin/env bash
# Run in the original Docker image, with the base project read-only and repair directory writable.
set -euo pipefail
umask 077
base=${1:?base experiment directory required}
repair_dir=${2:?repair directory required}
wheel_dir=${3:?verified wheel directory required}
image_id=${4:?original Docker image ID required}
here=$(cd "$(dirname "$0")" && pwd)
old_env="$base/env-appworld"
new_env="$repair_dir/env-appworld"
uv="$base/bin/uv"
export PYTHONDONTWRITEBYTECODE=1
export UV_NO_CONFIG=1
export UV_OFFLINE=1
export UV_CACHE_DIR=/tmp/uv
export UV_LINK_MODE=copy
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV

test "$(cat "$base/logs/docker-image-id.txt")" = "$image_id"
test "$(git -c safe.directory="$base/appworld-src" -C "$base/appworld-src" rev-parse HEAD)" = 3f2d53c1a096805adc86bd05227463683cdc5154
test "$(cat "$base/appworld-data/data/version.txt")" = 0.2.0
mkdir -p "$repair_dir"
exec 9>"$repair_dir/.build-env.lock"
flock 9
if [[ -e "$new_env" ]]; then
    test -f "$new_env/repair-receipt.json"
    "$new_env/bin/python" -I -B -c 'import appworld, sqlmodel, sqlalchemy; assert (sqlmodel.__version__, sqlalchemy.__version__) == ("0.0.44", "2.0.52")'
    "$uv" pip check --python "$new_env/bin/python"
    exit 0
fi

stage=$(mktemp -d "$repair_dir/.build-env.XXXXXXXX")
trap '[[ -z "$stage" ]] || rm -rf -- "$stage"' EXIT
# Preserve editable installs pointing to the original source and every other installed package.
cp -a --reflink=auto "$old_env/." "$stage/"
"$uv" pip install --python "$stage/bin/python" --no-index --no-deps --require-hashes \
    --find-links "$wheel_dir" -r "$here/appworld-db-requirements.txt"
"$uv" pip check --python "$stage/bin/python"

"$stage/bin/python" -I -B - "$base" "$old_env" "$stage" "$new_env" "$image_id" <<'PY'
from importlib import metadata
from pathlib import Path
import json
import re
import subprocess
import sys

import appworld
import sqlalchemy
import sqlmodel
from appworld.evaluator import evaluate_task

base, old_env, stage, new_env = map(Path, sys.argv[1:5])
image_id = sys.argv[5]
assert Path(sys.prefix) == stage
assert Path(appworld.__file__).resolve().is_relative_to(base / "appworld-src")
assert all(Path(lib.__file__).resolve().is_relative_to(stage) for lib in (sqlmodel, sqlalchemy))
def packages(env):
    site, = (env / "lib").glob("python*/site-packages")
    result = {}
    for package in metadata.distributions(path=[str(site)]):
        key = re.sub(r"[-_.]+", "-", package.metadata["Name"]).lower()
        if key in result:
            raise ValueError(f"Multiple distributions for {key}")
        result[key] = package.version
    return result

before, after = packages(old_env), packages(stage)
changes = {key: [before.get(key), after.get(key)] for key in before.keys() | after.keys()
           if before.get(key) != after.get(key)}
expected = {"sqlmodel": ["0.0.50", "0.0.44"], "sqlalchemy": ["2.1.10", "2.0.52"],
            "greenlet": [None, "3.5.6"]}
if changes != expected:
    raise RuntimeError(f"Unexpected environment differences: {changes}")
assert after["appworld"] == "0.2.0.dev0"
assert (sqlmodel.__version__, sqlalchemy.__version__) == ("0.0.44", "2.0.52")

# Copied console scripts and activation files may have absolute interpreter paths.
for f in (stage / "bin").iterdir():
    if not f.is_file() or f.is_symlink():
        continue
    data = f.read_bytes()
    if b"\x00" in data:
        continue
    updated = data.replace(bytes(old_env), bytes(new_env)).replace(bytes(stage), bytes(new_env))
    if data != updated:
        f.write_bytes(updated)

receipt = {
    "image": image_id, "python": sys.version.split()[0],
    "appworld_commit": subprocess.check_output(["git", "-c", f"safe.directory={base}/appworld-src",
        "-C", str(base / "appworld-src"), "rev-parse", "HEAD"], text=True).strip(),
    "data_version": (base / "appworld-data/data/version.txt").read_text().strip(),
    "changed_distributions": changes, "original_packages": before, "repaired_packages": after,
    "environment": str(new_env), "baseline_environment": str(old_env),
}
(stage / "repair-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print("Verified changed distributions:", changes)
print("Total distributions:", len(after))
PY

mv -T "$stage" "$new_env"
stage=
"$new_env/bin/python" -I -B -c 'import sys,sqlmodel,sqlalchemy; print(sys.executable,sqlmodel.__version__,sqlalchemy.__version__)'
"$uv" pip check --python "$new_env/bin/python"
