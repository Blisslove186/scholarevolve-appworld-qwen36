"""Validate and collect the original and expansion AppWorld test trajectories."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from typing import Any

import appworld_qwen36
import expansion_plan
import protocol


STAGES = ("normal", "challenge")
SETTINGS = (
    "model", "model_args", "temperature", "max_steps", "num_workers",
    "appworld_config", "task_deadline_seconds", "infra_retries", "request_timeout",
)
STAGE_FILES = (
    "complete.json", "experiment_config.json", "agent.py", "agent.spec.json",
    "evaluation.json", "trial1/runner_config.json", "trial1/runner.log",
    "trial1/runner_output.json", "trial1/trial.json",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read complete JSON: {path}") from error
    _require(isinstance(doc, dict), f"Expected a JSON object: {path}")
    return doc


def _fingerprint(path: Path) -> dict[str, Any]:
    digest = sha256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    return {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}


def _index(rows: Any, task_ids: list[str], label: str) -> dict[str, dict[str, Any]]:
    _require(isinstance(rows, list) and all(
        isinstance(row, dict) and isinstance(row.get("task_id"), str) for row in rows
    ), f"Invalid rows in {label}")
    index = {row["task_id"]: row for row in rows}
    _require(len(rows) == len(index) == len(task_ids) and set(index) == set(task_ids),
             f"Missing, duplicate or unexpected task IDs in {label}")
    return index


def _check_trajectory(cell: dict[str, Any], status: dict[str, Any], max_steps: int) -> None:
    task_id = cell["task_id"]
    steps = status.get("steps")
    trajectory = status.get("trajectory")
    reward = cell.get("reward")
    _require(cell.get("scored") is True and cell.get("infra_error") is False
             and type(reward) in (int, float) and reward in (0, 1)
             and status.get("infra_error") is False
             and isinstance(status.get("finished_at"), str)
             and isinstance(status.get("instruction"), str)
             and type(status.get("completed")) is bool,
             f"{task_id}: no complete native scoring/status record")
    _require(type(steps) is int and 0 <= steps <= max_steps
             and cell.get("steps") == steps and cell.get("completed") == status["completed"]
             and isinstance(trajectory, list)
             and 0 <= steps - len(trajectory) <= 1,
             f"{task_id}: inconsistent step and trajectory counts")
    if len(trajectory) < steps:
        _require(bool(status.get("error")), f"{task_id}: last model decision lacks an outcome")
    for step, entry in enumerate(trajectory, start=1):
        _require(isinstance(entry, dict) and entry.get("step") == step
                 and all(isinstance(entry.get(key), str) for key in ("raw_text", "code", "output"))
                 and isinstance(entry.get("usage"), dict) and isinstance(entry.get("metadata"), dict),
                 f"{task_id}: malformed trajectory step {step}")


def _native_manifest(directory: Path, task_ids: list[str]) -> dict[str, Any]:
    tasks = directory / "tasks"
    _require(tasks.is_dir(), f"Missing native AppWorld task directory: {tasks}")
    _require({child.name for child in tasks.iterdir() if child.is_dir()} == set(task_ids),
             f"Native AppWorld task IDs do not match the frozen roster: {tasks}")
    records = {}
    for task_id in task_ids:
        task_path = tasks / task_id
        for name in ("logs/environment_io.md", "logs/api_calls.jsonl",
                     "version/code.txt", "version/data.txt"):
            _require((task_path / name).is_file(), f"{task_id}: missing native file {name}")
        _require((task_path / "dbs").is_dir(), f"{task_id}: missing final native databases")
        files = []
        for path in sorted(task_path.rglob("*")):
            if path.is_file():
                _require(path.resolve().is_relative_to(task_path.resolve()),
                         f"{task_id}: native file lies outside its task directory")
                entry = _fingerprint(path)
                entry["path"] = path.relative_to(task_path).as_posix()
                files.append(entry)
        _require(any(entry["path"].startswith("dbs/") for entry in files),
                 f"{task_id}: missing final native database files")
        records[task_id] = {"path": str(task_path), "files": files}
    return {"path": str(directory), "tasks": records}


def _load_source(stage_dir: Path, stage: str, spec: dict[str, Any], appworld_root: Path
                 ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    task_ids = spec["task_ids"]
    receipt = _read(stage_dir / "complete.json")
    _require(receipt.get("stage") == stage and receipt.get("scored_tasks") == len(task_ids),
             f"Missing or incompatible completion receipt in {stage_dir}")
    files = {name: _fingerprint(stage_dir / name) for name in STAGE_FILES}
    config = _read(stage_dir / "trial1" / "runner_config.json")
    _require(config.get("task_ids") == task_ids and config.get("dataset") == spec["split"]
             and Path(config.get("appworld_root") or ".").resolve() == appworld_root
             and config.get("model") == appworld_qwen36.MODEL
             and type(config.get("max_steps")) is int,
             f"Runner configuration does not match the frozen roster in {stage_dir}")

    trial = _read(stage_dir / "trial1" / "trial.json")
    if files["trial1/trial.json"]["sha256"] != files["trial1/runner_output.json"]["sha256"]:
        _require(trial == _read(stage_dir / "trial1" / "runner_output.json"),
                 f"Native runner output and committed trial differ in {stage_dir}")
    cells = _index(trial.get("cells"), task_ids, f"{stage_dir}/cells")
    statuses = _index(trial.get("statuses"), task_ids, f"{stage_dir}/statuses")
    for task_id in task_ids:
        _check_trajectory(cells[task_id], statuses[task_id], config["max_steps"])

    # Check the saved per-stage aggregate against the committed single trial.
    evaluation = _read(stage_dir / "evaluation.json")
    evaluation_cells = _index(evaluation.get("cells"), task_ids, f"{stage_dir}/evaluation")
    _require(evaluation.get("trials") == 1 and evaluation.get("statuses") == trial["statuses"]
             and all(evaluation_cells[task_id].get("scored") is True
                     and evaluation_cells[task_id].get("reward") == cells[task_id]["reward"]
                     for task_id in task_ids),
             f"Stage evaluation and committed trial disagree in {stage_dir}")
    experiment = config.get("experiment_name")
    _require(isinstance(experiment, str) and experiment not in {"", ".", ".."}
             and "/" not in experiment and "\\" not in experiment,
             f"Unsafe or missing native experiment name in {stage_dir}")
    native_dir = appworld_root / "experiments" / "outputs" / experiment
    prompt = _fingerprint(Path(config.get("prompt_template") or "."))
    result = {"cells": [cells[task_id] for task_id in task_ids],
              "statuses": [statuses[task_id] for task_id in task_ids]}
    artifacts = {"split": spec["split"], "scored_tasks": len(task_ids),
                 "stage_path": str(stage_dir), "files": files, "prompt_template": prompt,
                 "appworld_native": _native_manifest(native_dir, task_ids)}
    settings = {key: config.get(key) for key in SETTINGS}
    settings["prompt_sha256"] = prompt["sha256"]
    return result, artifacts, settings


def _metrics(cells: list[dict[str, Any]], task_ids: list[str]) -> dict[str, Any]:
    # Same task completion and full-scenario success definitions as protocol.report.
    groups = protocol._group_tasks(task_ids, "expanded AppWorld sample")
    _require(all(len(group) == 3 for group in groups.values()),
             "Expanded evaluation requires all three variants of every sampled scenario")
    outcomes = {cell["task_id"]: cell["reward"] for cell in cells}
    passed = sum(outcomes[task_id] == 1 for task_id in task_ids)
    successful_groups = sum(all(outcomes[task_id] == 1 for task_id in group)
                            for group in groups.values())
    return {"tgc": {"success": passed, "scored": len(task_ids), "total": len(task_ids),
                    "percent": round(100 * passed / len(task_ids), 1)},
            "sgc": {"success": successful_groups, "scored": len(groups), "total": len(groups),
                    "percent": round(100 * successful_groups / len(groups), 1)},
            "mean_steps": round(mean(cell["steps"] for cell in cells), 2),
            "steps_observed": len(cells)}


def _write_once(path: Path, content: dict[str, Any]) -> None:
    if path.exists():
        _require(_read(path) == content,
                 f"Existing collection artifact differs; keeping it untouched: {path}")
    else:
        appworld_qwen36.write_json(path, content)


def _contracts(original: Path, expanded: Path, initial_manifest: Path, manifest: Path,
               root: Path) -> dict[str, Any]:
    original_inventory = original / "collection" / "collection-complete.json"
    inventory = _read(original_inventory)
    _require(inventory.get("state") == "complete"
             and inventory.get("total_verified_trajectories") == 74,
             "The initial 74 task trajectory collection is incomplete")
    expansion_execution = expanded / "expansion_execution.json"
    execution = _read(expansion_execution)
    frozen_original = _fingerprint(original_inventory)
    _require(execution.get("original_run_root") == str(original)
             and execution.get("initial_collection_sha256") == frozen_original["sha256"]
             and execution.get("expansion_manifest_sha256") == _fingerprint(manifest)["sha256"],
             "Expansion execution no longer matches the original collection and expanded roster")
    code_files = execution.get("files")
    _require(isinstance(code_files, dict)
             and {"expansion_run.py", "expansion_plan.py"} <= code_files.keys(),
             "Expansion execution contract does not identify the frozen launcher and plan")
    checkout = Path(__file__).resolve().parent
    for name in ("expansion_run.py", "expansion_plan.py", "expansion_collect.py"):
        if name in code_files:
            _require(_fingerprint(checkout / name)["sha256"] == code_files[name],
                     f"Expansion source differs from its frozen revision: {name}")
    records = {"initial_collection": frozen_original,
               "expansion_execution": _fingerprint(expansion_execution)}
    common = None
    for label, directory, frozen in (
        ("original", original, initial_manifest), ("delta", expanded, manifest),
    ):
        path = directory / "execution_contract.json"
        contract = _read(path)
        manifest_hash = contract.pop("manifest_sha256", None)
        _require(manifest_hash == _fingerprint(frozen)["sha256"]
                 and contract.get("appworld_root") == str(root)
                 and contract.get("model") == appworld_qwen36.MODEL
                 and contract.get("model_revision") == appworld_qwen36.MODEL_REVISION
                 and contract.get("source_commit") == appworld_qwen36.AUTHOR_COMMIT
                 and contract.get("appworld_source_commit") == appworld_qwen36.APPWORLD_COMMIT
                 and isinstance(contract.get("files"), dict) and bool(contract["files"]),
                 f"Wrong or incomplete frozen execution contract: {path}")
        _require(common is None or contract == common,
                 "Original and expanded runs have different frozen settings/code")
        common = contract
        records[label] = _fingerprint(path)
    return records


def _collect_locked(original_run_root: Path, run_root: Path, manifest: Path | None,
                    out: Path | None) -> dict[str, Any]:
    manifest = (manifest or run_root / "expansion_manifest.json").resolve()
    out = (out or run_root / "expanded_report.json").resolve()
    initial_manifest = original_run_root / "manifest.json"
    receipt_path = run_root / "complete.json"
    _require(out.is_relative_to(run_root) and out not in {manifest, receipt_path},
             "Place the report at a distinct path within the expansion directory")

    appworld_root = Path(_read(manifest)["appworld_root"]).resolve()
    plan = expansion_plan.verify(appworld_root, initial_manifest, manifest)
    execution_contracts = _contracts(original_run_root, run_root, initial_manifest,
                                     manifest, appworld_root)
    planned_ids: set[str] = set()
    stages = {}
    combined = {}
    baseline_settings = None
    for stage in STAGES:
        spec = plan["stages"][stage]
        initial_ids = spec["initial"]["task_ids"]
        delta_ids = spec["delta"]["task_ids"]
        full_ids = spec["full"]["task_ids"]
        _require(full_ids == initial_ids + delta_ids and len(full_ids) == len(set(full_ids))
                 and not (planned_ids & set(full_ids)), f"{stage}: overlapping or reordered roster")
        planned_ids.update(full_ids)
        original, original_artifacts, original_settings = _load_source(
            original_run_root / stage, stage, spec["initial"], appworld_root,
        )
        delta, delta_artifacts, delta_settings = _load_source(
            run_root / stage, stage, spec["delta"], appworld_root,
        )
        _require(original_settings == delta_settings
                 and (baseline_settings is None or baseline_settings == original_settings),
                 f"{stage}: model, sampler, runtime or prompt differ between cohorts")
        _require(original_artifacts["appworld_native"]["path"]
                 != delta_artifacts["appworld_native"]["path"],
                 f"{stage}: original and delta reuse the same native experiment")
        baseline_settings = original_settings
        merged = {"stage": stage, "split": spec["full"]["split"], "trials": 1,
                  "cells": original["cells"] + delta["cells"],
                  "statuses": original["statuses"] + delta["statuses"],
                  "cohorts": {"original": initial_ids, "delta": delta_ids}}
        combined[stage] = merged
        stages[stage] = {
            "split": merged["split"], "trials": 1, **_metrics(merged["cells"], full_ids),
            "sources": {
                "original": {**original_artifacts, **_metrics(original["cells"], initial_ids)},
                "delta": {**delta_artifacts, **_metrics(delta["cells"], delta_ids)},
            },
        }

    paths = {stage: run_root / stage / "combined_trial.json" for stage in STAGES}
    _require(out not in paths.values(), "The report must not replace a combined trajectory file")
    for stage, data in combined.items():
        path = paths[stage]
        _write_once(path, data)
        stages[stage]["combined_trial"] = _fingerprint(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "complete", "scope": "expanded_sample", "scored_tasks": len(planned_ids),
              "model": appworld_qwen36.MODEL, "model_revision": appworld_qwen36.MODEL_REVISION,
              "settings": baseline_settings, "initial_manifest": _fingerprint(initial_manifest),
              "expansion_manifest": _fingerprint(manifest),
              "execution_contracts": execution_contracts, "stages": stages}
    _write_once(out, report)
    receipt = {"status": "complete", "scored_tasks": len(planned_ids), "report": _fingerprint(out),
               "stages": {stage: stages[stage]["combined_trial"] for stage in STAGES}}
    _write_once(receipt_path, receipt)
    return receipt


def collect(original_run_root: Path, run_root: Path, manifest: Path | None = None,
            out: Path | None = None) -> dict[str, Any]:
    original_run_root = original_run_root.resolve(strict=True)
    run_root = run_root.resolve(strict=True)
    _require(original_run_root != run_root and not run_root.is_relative_to(original_run_root),
             "Use a separate expansion run directory outside the original run")
    lock = run_root / ".collection.lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"Collection is already running or was interrupted: {lock}") from error
    try:
        with stream:
            return _collect_locked(original_run_root, run_root, manifest, out)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-run-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        receipt = collect(args.original_run_root, args.run_root, args.manifest, args.out)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
