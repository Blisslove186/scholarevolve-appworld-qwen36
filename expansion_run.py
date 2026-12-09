"""Evaluate only the additional tasks in the frozen AppWorld expansion."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import appworld_qwen36 as baseline
import expansion_plan


STAGES = ("normal", "challenge")


def require_initial_collection(original: Path) -> Path:
    for stage, count in (("smoke", 2), ("dev", 12), ("normal", 18), ("challenge", 42)):
        receipt = baseline.load_json(original / stage / "complete.json")
        if (receipt.get("stage"), receipt.get("scored_tasks")) != (stage, count):
            raise ValueError(f"The initial {stage} stage has not been fully scored.")
    path = original / "collection" / "collection-complete.json"
    collection = baseline.load_json(path)
    if collection.get("state") != "complete" or collection.get("total_verified_trajectories") != 74:
        raise ValueError("Initial results and trajectories have not been fully verified.")
    return path


def freeze_contract(original: Path, expanded: Path, world: Path, app_python: Path, port: int) -> None:
    initial_collection = require_initial_collection(original)
    if not (original / "execution_contract.json").is_file():
        raise ValueError("The original execution contract is missing.")
    baseline.freeze_contract(original / "manifest.json", original, world, app_python, port)
    manifest = expanded / "expansion_manifest.json"
    baseline.freeze_contract(manifest, expanded, world, app_python, port)
    files = [Path(__file__), Path(expansion_plan.__file__), Path(__file__).with_name("expansion_collect.py")]
    record = {
        "original_run_root": str(original),
        "initial_collection_sha256": sha256(initial_collection.read_bytes()).hexdigest(),
        "expansion_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "files": {path.name: sha256(path.read_bytes()).hexdigest() for path in files},
    }
    path = expanded / "expansion_execution.json"
    if path.is_file() and baseline.load_json(path) != record:
        raise ValueError("The expansion code, plan, or initial artifact inventory changed.")
    if not path.exists():
        baseline.write_json(path, record)


def configuration(original: Path, stage: str, world: Path, app_python: Path, port: int) -> dict:
    frozen = baseline.load_json(original / stage / "experiment_config.json")
    expected = baseline.load_json(baseline.SETTINGS)
    expected["environment"].update({
        "root": str(world),
        "python": str(app_python),
        "workers": 8,
        "experiment_prefix": frozen["environment"]["experiment_prefix"],
    })
    expected["backbone"]["base_url"] = baseline.endpoint(port)
    if frozen != expected:
        raise ValueError(f"Initial {stage} settings differ from the frozen protocol.")
    frozen["environment"]["experiment_prefix"] = f"se-qwen36-expanded-{stage}-{uuid4().hex[:12]}"
    return frozen


def finish_stage(stage: str, path: Path, task_ids: list[str]) -> dict:
    score = baseline.validate_scoring(path, task_ids)
    runner = baseline.load_json(path / "trial1" / "runner_output.json")
    if sorted(status["task_id"] for status in runner["statuses"]) != sorted(task_ids):
        raise ValueError(f"The additional {stage} trajectories do not match the manifest.")
    record = {"stage": stage, **score}
    baseline.write_json(path / "complete.json", record)
    return record


def run_stage(args: argparse.Namespace) -> dict:
    stage = args.stage
    original = args.original_run_root.resolve(strict=True)
    expanded = args.run_root.resolve(strict=True)
    world = args.appworld_root.resolve(strict=True)
    app_python = args.appworld_python.resolve(strict=True)
    if original == expanded or not app_python.is_file():
        raise ValueError("Specify a separate expansion root and the original AppWorld interpreter.")
    plan = expansion_plan.verify(world, original / "manifest.json", expanded / "expansion_manifest.json")
    detail = plan["stages"][stage]
    task_ids = detail["delta"]["task_ids"]
    path = expanded / stage
    with (expanded / ".expansion-run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_contract(original, expanded, world, app_python, args.port)
        if stage == "challenge":
            preceding = baseline.load_json(expanded / "normal" / "complete.json")
            normal_count = plan["stages"]["normal"]["delta"]["tasks"]
            if preceding != {"stage": "normal", "scored_tasks": normal_count}:
                raise ValueError(f"Complete all {normal_count} additional Normal tasks before Challenge.")
        receipt = path / "complete.json"
        if receipt.is_file():
            outcome = baseline.load_json(receipt)
            if outcome != {"stage": stage, "scored_tasks": len(task_ids)}:
                raise ValueError(f"Invalid completion receipt for the additional {stage} tasks.")
            baseline.validate_scoring(path, task_ids)
            return outcome
        if (path / "trial1" / "trial.json").is_file():
            return finish_stage(stage, path, task_ids)
        if path.exists():
            if not args.retry_incomplete:
                raise ValueError(f"The additional {stage} attempt must be inspected before retrying.")
            saved = expanded / "failed_attempts"
            saved.mkdir(exist_ok=True)
            path.rename(saved / f"{stage}-{uuid4().hex[:12]}")

        baseline.verify_service(args.port)
        config = configuration(original, stage, world, app_python, args.port)
        path.mkdir()
        config_path = path / "experiment_config.json"
        baseline.write_json(config_path, config)
        env = {**os.environ, "BACKBONE_API_KEY": "EMPTY"}
        env.pop("SCHOLAREVOLVE_DEV_TRACE_DIR", None)
        command = [
            sys.executable, "-m", "scholarevolve", "evaluate",
            "--config", str(config_path), "--spec", str(baseline.SPEC),
            "--split", detail["delta"]["split"], "--trials", str(detail["trials"]), "--out", str(path),
        ]
        subprocess.run(command, cwd=baseline.ROOT, env=env, check=True)
        return finish_stage(stage, path, task_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--original-run-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--appworld-root", type=Path, required=True)
    parser.add_argument("--appworld-python", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--retry-incomplete", action="store_true")
    try:
        print(run_stage(parser.parse_args()), flush=True)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
