"""Explicit entry points for the ScholarEvolve AppWorld Initial Harness study."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

import protocol


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.6-27B"
MODEL_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
SETTINGS = ROOT / "configs" / "appworld_initial_qwen36.json"
SPEC = ROOT / "configs" / "appworld_initial_spec.json"
AUTHOR_COMMIT = "3ff3c73ac4849f0693a11e64a27e4048f5743bb7"
APPWORLD_COMMIT = "3f2d53c1a096805adc86bd05227463683cdc5154"
STAGES = tuple(protocol.RUN_SPECS)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def endpoint(port: int) -> str:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    return f"http://127.0.0.1:{port}/v1"


def verify_service(port: int) -> None:
    try:
        with urlopen(f"{endpoint(port)}/models", timeout=10) as response:
            model_list = json.load(response)
    except (OSError, URLError) as error:
        raise ValueError(f"The local vLLM endpoint is not ready on port {port}.") from error
    if MODEL not in {row.get("id") for row in model_list.get("data", [])}:
        raise ValueError(f"The endpoint does not advertise {MODEL}.")


def freeze_contract(
    manifest: Path, run_root: Path, appworld_root: Path, appworld_python: Path, port: int,
) -> None:
    code_paths = [SETTINGS, SPEC, Path(__file__), ROOT / "protocol.py", ROOT / "devcheck.py"]
    code_paths.extend(sorted((ROOT / "scholarevolve").rglob("*.py")))
    code_paths.append(ROOT / "scholarevolve" / "envs" / "appworld" / "prompt.txt")
    record = {
        "source_commit": AUTHOR_COMMIT,
        "appworld_source_commit": APPWORLD_COMMIT,
        "appworld_root": str(appworld_root),
        "appworld_python": str(appworld_python),
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "endpoint": endpoint(port),
        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "files": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in code_paths},
    }
    path = run_root / "execution_contract.json"
    if path.exists() and load_json(path) != record:
        raise ValueError("The campaign's settings or code changed. Prepare a new run root.")
    if not path.exists():
        write_json(path, record)


def support_stage(stage: str, run_root: Path) -> None:
    for earlier in STAGES[: STAGES.index(stage)]:
        receipt = run_root / earlier / "complete.json"
        if not receipt.is_file() or load_json(receipt).get("stage") != earlier:
            raise ValueError(f"Complete the {earlier} stage before starting {stage}.")


def validate_scoring(stage_path: Path, task_ids: list[str]) -> dict:
    trial = load_json(stage_path / "trial1" / "trial.json")
    cells = trial.get("cells", [])
    actual_ids = [str(cell.get("task_id")) for cell in cells]
    if sorted(actual_ids) != sorted(task_ids):
        raise ValueError("Official result task IDs do not match the fixed stage manifest.")
    if any(cell.get("scored") is not True or cell.get("infra_error") for cell in cells):
        raise ValueError("A task is missing an official score or has an unresolved infrastructure error.")
    return {"scored_tasks": len(cells)}


def run_stage(args: argparse.Namespace) -> dict:
    from devcheck import check_dev

    run_root = args.run_root.resolve()
    appworld_root = args.appworld_root.resolve()
    appworld_python = args.appworld_python.resolve()
    if not appworld_python.is_file():
        raise ValueError("The AppWorld Python interpreter does not exist.")
    manifest = run_root / "manifest.json"
    plan = protocol.verify(appworld_root, manifest)
    detail = plan["stages"][args.stage]
    stage_path = run_root / args.stage
    try:
        lock_stream = (run_root / ".run.lock").open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError("This campaign already has a run lock.") from error
    lock = run_root / ".run.lock"
    try:
        with lock_stream:
            lock_stream.write(f"{os.getpid()}\n")
        support_stage(args.stage, run_root)
        freeze_contract(manifest, run_root, appworld_root, appworld_python, args.port)
        complete = stage_path / "complete.json"
        if complete.is_file():
            return load_json(complete)
        if stage_path.exists():
            if not args.retry_incomplete:
                raise ValueError("This stage has an incomplete attempt. Use --retry-incomplete after checking it.")
            archive = run_root / "failed_attempts"
            archive.mkdir(exist_ok=True)
            stage_path.rename(archive / f"{args.stage}-{uuid4().hex[:12]}")
        verify_service(args.port)
        stage_path.mkdir()
        configuration = load_json(SETTINGS)
        configuration["environment"].update({
            "root": str(appworld_root),
            "python": str(appworld_python),
            "workers": 1 if args.stage == "smoke" else 8,
            "experiment_prefix": f"se-qwen36-{args.stage}-{uuid4().hex[:12]}",
        })
        configuration["backbone"]["base_url"] = endpoint(args.port)
        config_path = stage_path / "experiment_config.json"
        write_json(config_path, configuration)
        env = {**os.environ, "BACKBONE_API_KEY": "EMPTY"}
        env.pop("SCHOLAREVOLVE_DEV_TRACE_DIR", None)
        is_dev = args.stage in ("smoke", "dev")
        if is_dev:
            env["SCHOLAREVOLVE_DEV_TRACE_DIR"] = str(stage_path / "request_traces")
        command = [
            sys.executable, "-m", "scholarevolve", "evaluate",
            "--config", str(config_path), "--spec", str(SPEC),
            "--split", detail["split"], "--trials", str(detail["trials"]), "--out", str(stage_path),
        ]
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        summary = validate_scoring(stage_path, detail["task_ids"])
        if is_dev:
            summary["dev_checks"] = check_dev(stage_path, detail["task_ids"], smoke=args.stage == "smoke")
        receipt = {"stage": args.stage, **summary}
        write_json(complete, receipt)
        return receipt
    finally:
        lock.unlink()


GPU_ID = re.compile(r"GPU-[0-9a-fA-F-]+")


def verify_gpu_selection(uuids: list[str]) -> None:
    if len(uuids) != 4 or len(set(uuids)) != 4 or any(not GPU_ID.fullmatch(x) for x in uuids):
        raise ValueError("Provide four distinct full GPU UUIDs for TP=4.")
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits",
    ], text=True)
    memory = {}
    for line in output.splitlines():
        gpu, used = (field.strip() for field in line.split(",", 1))
        memory[gpu] = int(used)
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ], text=True)
    occupied = {line.split(",", 1)[0].strip() for line in processes.splitlines()}
    for gpu in uuids:
        if gpu not in memory or memory[gpu] > 64 or gpu in occupied:
            raise ValueError(f"Selected GPU does not appear idle: {gpu}")


def serve(args: argparse.Namespace) -> int:
    model_dir = args.model_dir.resolve()
    endpoint(args.port)
    files = ["config.json", "chat_template.jinja", "tokenizer.json", "model.safetensors.index.json"]
    if any(not (model_dir / name).is_file() for name in files):
        raise ValueError("The staged Qwen snapshot is missing configuration or tokenizer files.")
    weight_map = load_json(model_dir / files[-1]).get("weight_map", {})
    weights = {Path(filename) for filename in weight_map.values()}
    if len(weights) != 15 or any(
        name.is_absolute() or len(name.parts) != 1 or not (model_dir / name).is_file() for name in weights
    ):
        raise ValueError("The staged Qwen snapshot does not contain the expected 15 shards.")
    receipt = args.model_manifest.resolve()
    model_metadata = load_json(receipt)
    if model_metadata.get("model") != MODEL or model_metadata.get("revision") != MODEL_REVISION:
        raise ValueError("The staged model manifest does not identify the pinned model revision.")
    hashes = {row["path"]: row for row in model_metadata.get("files", [])}
    if any(p.name not in hashes or (model_dir / p).stat().st_size != hashes[p.name]["size"] for p in weights):
        raise ValueError("The shard sizes differ from the deployed model manifest.")
    version = subprocess.check_output([args.vllm_python, "-c", "from importlib.metadata import version; print(version('vllm'))"], text=True)
    if version.strip() != "0.27.1":
        raise ValueError(f"Expected vLLM 0.27.1, found {version.strip()}.")
    verify_gpu_selection(args.gpus)
    command = [
        args.vllm_python, "-m", "vllm.entrypoints.cli.main", "serve", str(model_dir),
        "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(args.port),
        "--dtype", "bfloat16", "--tensor-parallel-size", "4", "--max-model-len", "262144",
        "--reasoning-parser", "qwen3", "--language-model-only",
    ]
    return subprocess.call(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(args.gpus)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare", help="Freeze the four split lists offline.")
    prepare.add_argument("--appworld-root", type=Path, required=True)
    prepare.add_argument("--run-root", type=Path, required=True)
    prepare.add_argument("--smoke-id", action="append", required=True)
    run = sub.add_parser("run", help="Execute one authorized experiment stage.")
    run.add_argument("stage", choices=STAGES)
    run.add_argument("--appworld-root", type=Path, required=True)
    run.add_argument("--appworld-python", type=Path, required=True)
    run.add_argument("--run-root", type=Path, required=True)
    run.add_argument("--port", type=int, default=8000)
    run.add_argument("--retry-incomplete", action="store_true")
    report = sub.add_parser("report", help="Read stage aggregates without running anything.")
    report.add_argument("--run-root", type=Path, required=True)
    server = sub.add_parser("serve", help="Explicitly start the pinned local model service.")
    server.add_argument("--model-dir", type=Path, required=True)
    server.add_argument("--model-manifest", type=Path, required=True)
    server.add_argument("--vllm-python", required=True)
    server.add_argument("--gpus", nargs=4, required=True)
    server.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            result = protocol.prepare(args.appworld_root.resolve(), args.smoke_id, args.run_root.resolve() / "manifest.json")
        elif args.action == "run":
            result = run_stage(args)
        elif args.action == "report":
            result = protocol.report(args.run_root / "manifest.json", args.run_root)
        else:
            return serve(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
