"""Prepare fixed AppWorld task groups and read aggregate rollout results."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
from typing import Any


SAMPLE_SEED = 20261207
OFFICIAL_COUNTS = {"dev": (57, 19), "test_normal": (168, 56), "test_challenge": (417, 139)}
RUN_SPECS = {
    "smoke": {"source_split": "dev", "split": "dev_se_qwen36_smoke", "tasks": 2, "scenarios": 2, "trials": 1},
    "dev": {"source_split": "dev", "split": "dev_se_qwen36_12", "tasks": 12, "scenarios": 4, "trials": 1},
    "normal": {"source_split": "test_normal", "split": "test_normal_se_qwen36_18", "tasks": 18, "scenarios": 6, "trials": 1},
    "challenge": {"source_split": "test_challenge", "split": "test_challenge_se_qwen36_42", "tasks": 42, "scenarios": 14, "trials": 1},
}
TASK_ID = re.compile(r"[A-Za-z0-9-]+_[123]\Z")
DATASET_DIR = Path("data", "datasets")
MANIFEST_VERSION = 1


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _group_tasks(task_ids: list[str], label: str) -> dict[str, list[str]]:
    groups = defaultdict(list)
    seen = set()
    for task_id in task_ids:
        if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
            raise ValueError(f"Invalid bare AppWorld task ID {task_id!r} in {label}")
        if task_id in seen:
            raise ValueError(f"Duplicate task ID {task_id!r} in {label}")
        seen.add(task_id)
        scenario, _ = task_id.rsplit("_", 1)
        groups[scenario].append(task_id)
    return {scenario: sorted(variants) for scenario, variants in groups.items()}


def _official_source(root: Path, split: str) -> tuple[dict[str, list[str]], dict[str, Any]]:
    relative_path = DATASET_DIR / f"{split}.txt"
    path = root / relative_path
    raw = path.read_bytes()
    # AppWorld's task loader removes optional colon-delimited dataset tags.
    task_ids = [line.partition(":")[0].strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
    groups = _group_tasks(task_ids, str(path))
    if (len(task_ids), len(groups)) != OFFICIAL_COUNTS[split]:
        raise ValueError(f"{path} has {len(task_ids)} tasks in {len(groups)} scenarios; expected {OFFICIAL_COUNTS[split]}")
    for scenario, variants in groups.items():
        if variants != [f"{scenario}_{index}" for index in (1, 2, 3)]:
            raise ValueError(f"Incomplete scenario {scenario!r} in {path}")
    return groups, {
        "relative_file": relative_path.as_posix(),
        "file_sha256": sha256(raw).hexdigest(),
        "tasks": len(task_ids),
        "scenarios": len(groups),
    }


def _sample_scenarios(groups: dict[str, list[str]], split: str, count: int, exclude: set[str]) -> list[str]:
    available = groups.keys() - exclude
    if len(available) < count:
        raise ValueError(f"Cannot sample {count} scenarios from {split}: only {len(available)} eligible")
    return sorted(available, key=lambda scenario: (sha256(f"{SAMPLE_SEED}:{split}:{scenario}".encode()).digest(), scenario))[:count]


def _split_bytes(task_ids: list[str]) -> bytes:
    return ("\n".join(task_ids) + "\n").encode("utf-8")


def _expected_manifest(root: Path, smoke_ids: list[str]) -> dict[str, Any]:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"AppWorld root is not a directory: {root}")
    if not isinstance(smoke_ids, list) or len(smoke_ids) != RUN_SPECS["smoke"]["tasks"]:
        raise ValueError("Specify two bare AppWorld dev task IDs for the smoke run")
    smoke_groups = _group_tasks(smoke_ids, "smoke tasks")
    if len(smoke_groups) != RUN_SPECS["smoke"]["scenarios"]:
        raise ValueError("Smoke tasks must come from two different dev scenarios")

    groups_by_split = {}
    sources = {}
    for split in OFFICIAL_COUNTS:
        groups_by_split[split], sources[split] = _official_source(root, split)
    for scenario, variants in smoke_groups.items():
        if variants[0] not in groups_by_split["dev"].get(scenario, []):
            raise ValueError(f"Smoke task {variants[0]!r} is not a member of the official dev split")

    stages = {}
    for stage, spec in RUN_SPECS.items():
        source_split = spec["source_split"]
        groups = groups_by_split[source_split]
        if stage == "smoke":
            scenarios = list(smoke_groups)
            task_ids = list(smoke_ids)
        else:
            excluded = set(smoke_groups) if stage == "dev" else set()
            scenarios = _sample_scenarios(groups, source_split, spec["scenarios"], excluded)
            task_ids = [task_id for scenario in scenarios for task_id in groups[scenario]]
        for task_id in task_ids:
            task_path = root / "data" / "tasks" / task_id
            if not task_path.is_dir():
                raise ValueError(f"AppWorld task directory is missing: {task_path}")
        relative_file = DATASET_DIR / f"{spec['split']}.txt"
        stages[stage] = {**spec, "scenario_ids": scenarios, "task_ids": task_ids,
                         "relative_file": relative_file.as_posix(),
                         "file_sha256": sha256(_split_bytes(task_ids)).hexdigest()}

    return {"version": MANIFEST_VERSION, "appworld_root": str(root), "sample_seed": SAMPLE_SEED,
            "sampling_rule": "ascending SHA-256 of seed:source_split:scenario_id",
            "smoke_ids": list(smoke_ids), "sources": sources, "stages": stages}


def _planned_splits(root: Path, manifest: dict[str, Any]) -> dict[Path, bytes]:
    return {root / stage["relative_file"]: _split_bytes(stage["task_ids"])
            for stage in manifest["stages"].values()}


def _check_existing(path: Path, expected: bytes) -> None:
    if not path.is_file() or path.read_bytes() != expected:
        raise ValueError(f"Existing file differs from the experiment protocol: {path}")


def prepare(root: Path, smoke_ids: list[str], manifest: Path) -> dict[str, Any]:
    """Write only this experiment's split files and manifest; identical reruns are safe."""
    root = Path(root).resolve(strict=True)
    manifest = Path(manifest).resolve()
    result = _expected_manifest(root, smoke_ids)
    planned = _planned_splits(root, result)
    dataset_paths = {root / entry["relative_file"] for entry in result["sources"].values()}
    if manifest in {path.resolve() for path in (*planned, *dataset_paths)}:
        raise ValueError("Manifest path must differ from all source and generated split files")
    planned[manifest] = _json_bytes(result)
    for path, content in planned.items():
        if path.exists() or path.is_symlink():
            _check_existing(path, content)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    for path, content in planned.items():
        try:
            with path.open("xb") as stream:
                stream.write(content)
        except FileExistsError:
            _check_existing(path, content)
    return result


def verify(root: Path, manifest: Path) -> dict[str, Any]:
    """Check source splits and every prepared task list before a run."""
    root = Path(root).resolve(strict=True)
    actual = _read_json(Path(manifest))
    expected = _expected_manifest(root, actual.get("smoke_ids"))
    if actual != expected:
        raise ValueError(f"Manifest no longer matches the AppWorld datasets and sampling protocol: {manifest}")
    for path, content in _planned_splits(root, expected).items():
        _check_existing(path, content)
    return expected


def _report_stage(stage: str, spec: dict[str, Any], trial_path: Path) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"Invalid manifest stage {stage}")
    task_ids = spec.get("task_ids")
    if not isinstance(task_ids, list):
        raise ValueError(f"Manifest stage {stage} lacks a task list")
    groups = _group_tasks(task_ids, f"manifest stage {stage}")
    expected = RUN_SPECS[stage]
    if (len(task_ids) != expected["tasks"] or len(groups) != expected["scenarios"]
            or spec.get("scenario_ids") != list(groups)
            or any(spec.get(key) != value for key, value in expected.items())):
        raise ValueError(f"Manifest stage {stage} does not match the experiment protocol")
    if stage != "smoke" and any(len(variants) != 3 for variants in groups.values()):
        raise ValueError(f"Manifest stage {stage} must contain complete scenarios")
    if spec.get("file_sha256") != sha256(_split_bytes(task_ids)).hexdigest():
        raise ValueError(f"Manifest stage {stage} task list hash does not match")

    committed = trial_path.is_file()
    result_path = trial_path if committed else trial_path.with_name("runner_output.json")
    result_available = result_path.is_file()
    result = _read_json(result_path) if result_available else {"cells": []}
    if not isinstance(result.get("cells"), list):
        raise ValueError(f"Result file has no cells list: {result_path}")
    seen = set()
    outcomes = {}
    decisions = []
    counts = Counter()
    eligible = set(task_ids)
    for cell in result["cells"]:
        if not isinstance(cell, dict) or not isinstance(cell.get("task_id"), str):
            raise ValueError(f"Result cell lacks a task ID in {result_path}")
        task_id = cell["task_id"]
        if task_id not in eligible or task_id in seen:
            raise ValueError(f"Result contains unexpected or duplicate task ID {task_id!r} in {result_path}")
        seen.add(task_id)
        if cell.get("infra_error") is True:
            counts["infrastructure_errors"] += 1
        elif cell.get("scored") is True:
            reward = cell.get("reward")
            if type(reward) not in (int, float) or reward not in (0, 1):
                raise ValueError(f"Expected a binary AppWorld reward for {task_id!r} in {result_path}")
            outcomes[task_id] = int(reward)
            if type(cell.get("steps")) is int and cell["steps"] >= 0:
                decisions.append(cell["steps"])
        else:
            counts["unscored"] += 1

    complete = committed and len(outcomes) == len(task_ids)
    complete_groups = [variants for variants in groups.values() if len(variants) == 3]
    scored_groups = [variants for variants in complete_groups if all(task_id in outcomes for task_id in variants)]
    successful_groups = sum(all(outcomes[task_id] == 1 for task_id in variants) for variants in scored_groups)
    successes = sum(outcomes.values())
    return {
        "split": spec["split"],
        "trial_file": str(trial_path),
        "result_file": str(result_path) if result_available else None,
        "status": "complete" if complete else "incomplete" if result_available else "missing",
        "tgc": {"success": successes, "scored": len(outcomes), "total": len(task_ids),
                "percent": round(100 * successes / len(task_ids), 1) if complete else None},
        "sgc": {"success": successful_groups, "scored": len(scored_groups), "total": len(complete_groups),
                "percent": round(100 * successful_groups / len(complete_groups), 1)
                if complete else None} if complete_groups else None,
        "infrastructure_errors": counts["infrastructure_errors"],
        "unscored": counts["unscored"],
        "missing_tasks": len(task_ids) - len(seen),
        "mean_steps": round(mean(decisions), 2) if decisions else None,
        "steps_observed": len(decisions),
    }


def report(manifest: Path, runs_root: Path) -> dict[str, Any]:
    """Summarize the selected cohorts. Only complete cohorts receive percentages."""
    plan = _read_json(Path(manifest))
    stages = plan.get("stages")
    if (plan.get("version") != MANIFEST_VERSION or plan.get("sample_seed") != SAMPLE_SEED
            or not isinstance(stages, dict) or stages.keys() != RUN_SPECS.keys()):
        raise ValueError(f"Invalid experiment manifest: {manifest}")
    runs_root = Path(runs_root)
    return {"manifest": str(Path(manifest)), "runs_root": str(runs_root), "stages": {
        stage: _report_stage(stage, stages[stage], runs_root / stage / "trial1" / "trial.json")
        for stage in RUN_SPECS
    }}
