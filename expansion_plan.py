"""Extend the fixed test cohorts while preserving their original task prefixes."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import protocol


MANIFEST_VERSION = 1
SCENARIO_COUNTS = {"normal": 18, "challenge": 42}


def _cohort(
    root: Path,
    source_split: str,
    split: str,
    scenario_ids: list[str],
    groups: dict[str, list[str]],
) -> dict[str, Any]:
    task_ids = [task_id for scenario in scenario_ids for task_id in groups[scenario]]
    for task_id in task_ids:
        task_path = root / "data" / "tasks" / task_id
        if not task_path.is_dir():
            raise ValueError(f"AppWorld task directory is missing: {task_path}")
    relative_file = protocol.DATASET_DIR / f"{split}.txt"
    return {
        "source_split": source_split,
        "split": split,
        "tasks": len(task_ids),
        "scenarios": len(scenario_ids),
        "trials": 1,
        "scenario_ids": scenario_ids,
        "task_ids": task_ids,
        "relative_file": relative_file.as_posix(),
        "file_sha256": sha256(protocol._split_bytes(task_ids)).hexdigest(),
    }


def _expected(root: Path, initial_manifest: Path) -> dict[str, Any]:
    initial_bytes = initial_manifest.read_bytes()
    initial = protocol.verify(root, initial_manifest)
    if initial_manifest.read_bytes() != initial_bytes:
        raise ValueError(f"Initial manifest changed while being verified: {initial_manifest}")

    stages = {}
    for stage, target_scenarios in SCENARIO_COUNTS.items():
        previous = initial["stages"][stage]
        source_split = previous["source_split"]
        groups, source = protocol._official_source(root, source_split)
        if source != initial["sources"][source_split]:
            raise ValueError(f"Official split changed while being verified: {source_split}")

        scenarios = protocol._sample_scenarios(groups, source_split, target_scenarios, set())
        previous_count = previous["scenarios"]
        if scenarios[:previous_count] != previous["scenario_ids"]:
            raise ValueError(f"Expanded {stage} scenarios do not preserve the original order")

        full = _cohort(root, source_split, f"{source_split}_se_qwen36_{target_scenarios * 3}",
                       scenarios, groups)
        delta_count = target_scenarios - previous_count
        delta = _cohort(root, source_split, f"{source_split}_se_qwen36_delta{delta_count * 3}",
                        scenarios[previous_count:], groups)
        if full["task_ids"] != previous["task_ids"] + delta["task_ids"]:
            raise ValueError(f"Expanded {stage} tasks do not preserve the original task prefix")
        stages[stage] = {
            "source_split": source_split,
            "trials": previous["trials"],
            "initial": previous,
            "full": full,
            "delta": delta,
        }

    return {
        "version": MANIFEST_VERSION,
        "appworld_root": str(root),
        "sample_seed": initial["sample_seed"],
        "sampling_rule": initial["sampling_rule"],
        "initial_manifest": str(initial_manifest),
        "initial_manifest_sha256": sha256(initial_bytes).hexdigest(),
        "sources": initial["sources"],
        "stages": stages,
    }


def _planned_splits(root: Path, manifest: dict[str, Any]) -> dict[Path, bytes]:
    return {
        root / cohort["relative_file"]: protocol._split_bytes(cohort["task_ids"])
        for stage in manifest["stages"].values()
        for cohort in (stage["full"], stage["delta"])
    }


def prepare(root: Path, initial_manifest: Path, manifest: Path) -> dict[str, Any]:
    """Freeze both test unions and their delta lists without replacing existing files."""
    root = Path(root).resolve(strict=True)
    initial_manifest = Path(initial_manifest).resolve(strict=True)
    manifest = Path(manifest).resolve()
    if initial_manifest == manifest:
        raise ValueError("Expansion and initial manifests must be distinct files")

    plan = _expected(root, initial_manifest)
    planned = _planned_splits(root, plan)
    protected = {path.resolve() for path in planned}
    protected.update((root / entry["relative_file"]).resolve() for entry in plan["sources"].values())
    protected.update((root / protocol.DATASET_DIR / f"{spec['split']}.txt").resolve()
                     for spec in protocol.RUN_SPECS.values())
    if manifest in protected:
        raise ValueError("Expansion manifest must differ from all source and generated split files")

    planned[manifest] = protocol._json_bytes(plan)
    for path, content in planned.items():
        if path.exists() or path.is_symlink():
            protocol._check_existing(path, content)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    for path, content in planned.items():
        try:
            with path.open("xb") as stream:
                stream.write(content)
        except FileExistsError:
            protocol._check_existing(path, content)
    return plan


def verify(root: Path, initial_manifest: Path, manifest: Path) -> dict[str, Any]:
    """Verify the original manifest, all split hashes, and exact expansion prefixes."""
    root = Path(root).resolve(strict=True)
    initial_manifest = Path(initial_manifest).resolve(strict=True)
    manifest = Path(manifest).resolve()
    actual = protocol._read_json(manifest)
    expected = _expected(root, initial_manifest)
    if actual != expected:
        raise ValueError(f"Expansion manifest no longer matches the frozen original protocol: {manifest}")
    for path, content in _planned_splits(root, expected).items():
        protocol._check_existing(path, content)
    return expected
