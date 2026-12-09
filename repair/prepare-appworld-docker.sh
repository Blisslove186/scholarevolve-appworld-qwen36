#!/usr/bin/env bash
# From the lab host: bash setup/prepare-appworld-docker.sh BASE REPAIR_DIR [WHEELHOUSE]
set -euo pipefail
umask 077
base=$(realpath "${1:?base experiment directory required}")
repair_dir=$(realpath -m "${2:?repair directory required}")
case "$repair_dir/" in "$base"/repairs/*/) ;; *) echo 'Repair destination must be a separate directory under BASE/repairs.' >&2; exit 1 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$repair_dir/wheels"
wheel_dir=$(realpath "${3:-$repair_dir/wheels}")
image_id=$(cat "$base/logs/docker-image-id.txt")
opts=(--rm --pull never --read-only --cpus 2 --memory 3g --cap-drop ALL --security-opt no-new-privileges
      --user "$(id -u):$(id -g)" --env HOME=/tmp --env NVIDIA_VISIBLE_DEVICES=void
      --env CUDA_VISIBLE_DEVICES= --tmpfs /tmp:rw,exec,size=384m)

# A supplied wheelhouse is always offline. The default downloads missing pinned wheels.
if [[ $# -lt 3 ]] && [[ ! -f "$wheel_dir/sqlmodel-0.0.44-py3-none-any.whl" ||
       ! -f "$wheel_dir/sqlalchemy-2.0.52-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl" ||
       ! -f "$wheel_dir/greenlet-3.5.6-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" ]]; then
    docker run "${opts[@]}" --network host -e http_proxy=http://127.0.0.1:7890 -e https_proxy=http://127.0.0.1:7890 \
        -e PIP_CONSTRAINT=/dev/null -e PIP_CONFIG_FILE=/dev/null -v "$here:/repair-setup:ro" -v "$wheel_dir:/repair-wheels:rw" \
        --entrypoint python "$image_id" -m pip download --index-url https://pypi.org/simple --no-deps --only-binary=:all: \
        --require-hashes --dest /repair-wheels -r /repair-setup/appworld-db-requirements.txt
fi
docker run "${opts[@]}" --network none -v "$base:$base:ro" -v "$repair_dir:$repair_dir:rw" \
    -v "$here:/repair-setup:ro" -v "$wheel_dir:/repair-wheels:ro" --entrypoint bash "$image_id" \
    /repair-setup/build-appworld-env.sh "$base" "$repair_dir" /repair-wheels "$image_id"
