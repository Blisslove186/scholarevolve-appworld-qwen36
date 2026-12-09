"""Run the archived test batches in a new, independently scored AppWorld experiment."""

import argparse
from copy import deepcopy
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

BASE = Path("/public/trb/scholarevolve-appworld-qwen36-3190449")
REPAIR = BASE / "repairs/appworld-dependencies-v1"
SOURCE = BASE / "src"
WORLD = BASE / "appworld-data"
PYTHON = REPAIR / "env-appworld/bin/python"
sys.path.insert(0, str(SOURCE))
import appworld_qwen36 as baseline
import expansion_collect as collect


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_plan(cohort):
    expanded = BASE / "runs/expanded-qwen36"
    report = baseline.load_json(expanded / "expanded_report.json")
    contract = baseline.load_json(BASE / "runs/initial-qwen36/execution_contract.json")
    for file, expected in contract["files"].items():
        if digest(SOURCE / file) != expected:
            raise ValueError(f"Historical source hash mismatch: {file}")
    manifest = expanded / "expansion_manifest.json"
    if digest(manifest) != report["expansion_manifest"]["sha256"]:
        raise ValueError("Historical expansion manifest changed")
    if ((BASE / "weights-ready").read_text().strip() != baseline.MODEL_REVISION
            or report["model_revision"] != baseline.MODEL_REVISION
            or (WORLD / "data/version.txt").read_text().strip() != "0.2.0"):
        raise ValueError("Model revision or AppWorld data version mismatch")
    model = BASE / "models/Qwen3.6-27B-6a9e13b"
    weight_manifest = baseline.load_json(BASE / "inputs/Qwen3.6-27B-6a9e13b.manifest.json")
    if (weight_manifest["model"], weight_manifest["revision"]) != (baseline.MODEL, baseline.MODEL_REVISION):
        raise ValueError("Wrong transfer manifest for the pinned model")
    shards = set(baseline.load_json(model / "model.safetensors.index.json")["weight_map"].values())
    if len(shards) != 15 or not shards.issubset(row["path"] for row in weight_manifest["files"]):
        raise ValueError("Incomplete model shard index")
    for item in weight_manifest["files"]:
        file = model / item["path"]
        if file.stat().st_size != item["size"]:
            raise ValueError(f"Wrong file size for {file.name}")
        if file.name not in shards and digest(file) != item["sha256"]:
            raise ValueError(f"Model configuration or tokenizer hash mismatch: {file.name}")
    versions = {p: version(p) for p in ("appworld", "SQLAlchemy", "sqlmodel")}
    if versions != {"appworld": "0.2.0.dev0", "SQLAlchemy": "2.0.52", "sqlmodel": "0.0.44"}:
        raise ValueError(f"Wrong AppWorld interpreter or package versions: {versions}")

    by_stage = baseline.load_json(manifest)["stages"]
    selected = set()
    if cohort == "affected37":
        audit = baseline.load_json(BASE / "diagnostics/2026-12-08/appworld-scoring-audit.json")
        details = audit["splits"]["challenge"]["by_task"]
        selected = {tid for tid, row in details.items() if row["datetime_write_error_steps"]
                    or row["aware_naive_compare_error_steps"]}
        if len(selected) != 37:
            raise ValueError("The archive does not identify 37 affected episodes")

    batches = []
    for part, source_key in (("initial", "original"), ("delta", "delta")):
        for stage in ("normal", "challenge"):
            spec = by_stage[stage][part]
            original = report["stages"][stage]["sources"][source_key]
            old_dir = Path(original["stage_path"])
            ids = spec["task_ids"]
            original_file = WORLD / spec["relative_file"]
            for filename in ("experiment_config.json", "trial1/runner_config.json"):
                if digest(old_dir / filename) != original["files"][filename]["sha256"]:
                    raise ValueError(f"Historical configuration mismatch: {old_dir / filename}")
            if baseline.load_json(old_dir / "experiment_config.json")["backbone"]["base_url"] != baseline.endpoint(37495):
                raise ValueError(f"Archived endpoint differs from the private Docker endpoint in {old_dir}")
            if (digest(original_file) != spec["file_sha256"] or
                    original_file.read_text().splitlines() != ids or
                    baseline.load_json(old_dir/"trial1/runner_config.json")["task_ids"] != ids):
                raise ValueError(f"Frozen task IDs differ in {part}/{stage}")
            chosen = [tid for tid in ids if tid in selected] if cohort == "affected37" else ids
            if not chosen:
                continue
            split = spec["split"] if cohort == "full180" else spec["split"] + "_repair_affected"
            batches.append(dict(name=f"{part}-{stage}", stage=stage, split=split, task_ids=chosen,
                                archived_config=str(old_dir / "experiment_config.json")))
    ordered = [tid for job in batches for tid in job["task_ids"]]
    expected = 180 if cohort == "full180" else 37
    if len(set(ordered)) != len(ordered) or len(ordered) != expected:
        raise ValueError("Duplicate or missing test tasks")
    if cohort == "full180" and [len(job["task_ids"]) for job in batches] != [18,42,36,84]:
        raise ValueError("Unexpected historical batch sizes")
    return dict(cohort=cohort, model=baseline.MODEL, model_revision=baseline.MODEL_REVISION,
                scorer="AppWorld native", packages=versions, expected_settings=report["settings"],
                paper_harness="Initial", batches=batches)


def setup_world(world, jobs):
    data = world / "data"
    datasets = data / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    for src in (WORLD / "data").iterdir():
        if src.name == "datasets":
            continue
        dest = data / src.name
        if not dest.exists():
            dest.symlink_to(src, target_is_directory=src.is_dir())
        if dest.resolve() != src.resolve():
            raise ValueError(f"Unexpected input path {dest}")
    for src in (WORLD / "data/datasets").glob("*.txt"):
        dest = datasets / src.name
        if not dest.exists():
            dest.symlink_to(src)
        if dest.resolve() != src.resolve():
            raise ValueError(f"Unexpected archived split link {dest}")
    for job in jobs:
        path = datasets / (job["split"] + ".txt")
        if not path.exists():
            with path.open("x") as stream:
                stream.write("\n".join(job["task_ids"]) + "\n")
        if path.read_text().splitlines() != job["task_ids"]:
            raise ValueError(f"Wrong planned split {path}")
    (world / "experiments/outputs").mkdir(parents=True, exist_ok=True)


def score_reported_timeouts(attempt, job):
    """Build a scored view of the completed attempt and retain the raw output."""
    from scholarevolve.envs.base import Evaluation
    from scholarevolve.utils import safe_name

    raw = attempt / "trial1" / "runner_output.json"
    trial = deepcopy(baseline.load_json(raw))
    task_ids = job["task_ids"]
    cells = collect._index(trial.get("cells"), task_ids, f"{raw}/cells")
    statuses = collect._index(trial.get("statuses"), task_ids, f"{raw}/statuses")
    timeout_ids = []
    for task_id in task_ids:
        cell, status = cells[task_id], statuses[task_id]
        if cell.get("scored") is True and not cell.get("infra_error"):
            if status.get("infra_error"):
                raise ValueError(f"{task_id}: native score and status disagree")
            continue
        if (cell.get("scored") is not False or cell.get("infra_error") is not True
                or status.get("infra_error") is not True or status.get("completed") is not False
                or status.get("error_stage") != "model_request"
                or str(status.get("error") or "").partition(":")[0] != "APITimeoutError"
                or cell.get("reward") != 0 or cell.get("completed") is not False):
            raise ValueError(f"{task_id}: unscored for a reason outside the timeout policy")
        cell.update(scored=True, infra_error=False, score_source="model_request_timeout_policy")
        status.update(infra_error=False, stopped_reason="model_request_timeout",
                      original_infra_error=True)
        timeout_ids.append(task_id)
    if not timeout_ids:
        raise ValueError(f"No terminal model request timeouts in {raw}")

    view = attempt.with_name(f"timeout-scored-{attempt.name}")
    trial_dir = view / "trial1"
    trial_dir.mkdir(parents=True, exist_ok=True)
    for relative in ("experiment_config.json", "agent.py", "agent.spec.json",
                     "trial1/runner_config.json", "trial1/runner.log"):
        source, destination = attempt / relative, view / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        if not destination.is_symlink():
            destination.symlink_to(source)
        if destination.resolve() != source.resolve():
            raise ValueError(f"Unexpected original-artifact link: {destination}")

    aggregate = [
        dict(task_id=task_id, reward=float(cells[task_id]["reward"]),
             scored=True, trials=1, trial_rewards=[float(cells[task_id]["reward"])])
        for task_id in sorted(task_ids)
    ]
    mean = round(sum(row["reward"] for row in aggregate) / len(aggregate), 6)
    result = Evaluation(label=f"{safe_name(baseline.SPEC.stem)}-{job['split']}",
                        split=job["split"], cells=aggregate, statuses=trial["statuses"],
                        trials=1, trial_means=[mean])
    collect._write_once(trial_dir / "runner_output.json", trial)
    collect._write_once(trial_dir / "trial.json", trial)
    collect._write_once(view / "evaluation.json", result.to_json())
    collect._write_once(view / "timeout-policy.json", {
        "policy": "terminal AppWorld model request APITimeoutError counts as incorrect",
        "original_runner_output": collect._fingerprint(raw),
        "task_ids": timeout_ids,
        "other_tasks_kept": len(task_ids) - len(timeout_ids),
    })
    print("Model request timeouts scored as incorrect:", ", ".join(timeout_ids), flush=True)
    return view


def execute_batch(run, world, job, settings):
    name, ids, split = job["name"], job["task_ids"], job["split"]
    directory = run / name
    directory.mkdir(exist_ok=True)
    receipt = directory / "accepted.json"
    if receipt.is_file():
        attempt = directory / baseline.load_json(receipt)["attempt"]
    else:
        finished = sorted((p for p in directory.glob("attempt-*")
                           if (p / "trial1/runner_output.json").is_file()),
                          key=lambda p: (p / "trial1/runner_output.json").stat().st_mtime)
        if finished:
            attempt = finished[-1]
        else:
            attempt = directory / f"attempt-{uuid4().hex[:12]}"
            attempt.mkdir()
            config = baseline.load_json(Path(job["archived_config"]))
            config["environment"].update(root=str(world), python=str(PYTHON),
                                         experiment_prefix=f"repair-{name}-{attempt.name}")
            config["backbone"]["base_url"] = baseline.endpoint(37495)
            config_file = attempt / "experiment_config.json"
            baseline.write_json(config_file, config)
            env = dict(os.environ, BACKBONE_API_KEY="EMPTY", APPWORLD_ROOT=str(world))
            env.pop("SCHOLAREVOLVE_DEV_TRACE_DIR", None)
            with (attempt / "evaluate.log").open("ab") as log:
                process = subprocess.run([str(PYTHON), "-B", "-m", "scholarevolve", "evaluate",
                                          "--config", str(config_file), "--spec", str(baseline.SPEC),
                                          "--split", split, "--trials", "1", "--out", str(attempt)],
                                         cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT)
            if not (attempt / "trial1/runner_output.json").is_file():
                process.check_returncode()
                raise RuntimeError(f"{name}: evaluation returned without a runner output")
        if not (attempt / "evaluation.json").is_file():
            attempt = score_reported_timeouts(attempt, job)
        score = baseline.validate_scoring(attempt, ids)
        collect._write_once(attempt / "complete.json", dict(stage=job["stage"], **score))
    trial, artifacts, actual = collect._load_source(attempt, job["stage"], job, world)
    if actual != settings:
        raise ValueError(f"Runtime settings differ from the original {name} contract")
    policy_file = attempt / "timeout-policy.json"
    if policy_file.is_file():
        timeout_policy = baseline.load_json(policy_file)
        raw = timeout_policy["original_runner_output"]
        if collect._fingerprint(Path(raw["path"])) != raw:
            raise ValueError(f"Original timeout evidence changed for {name}")
        artifacts["timeout_policy"] = timeout_policy
    collect._write_once(receipt, {"attempt": attempt.name, "task_ids": ids})
    return trial, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=["full180","affected37"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    plan = validate_plan(args.cohort)
    run = REPAIR / "runs" / args.cohort
    world = run / "world"
    run.mkdir(exist_ok=True, parents=True)
    with (run / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup_world(world, plan["batches"])
        collect._write_once(run / "plan.json", plan)
        print(json.dumps({b["name"]:len(b["task_ids"]) for b in plan["batches"]}),flush=True)
        if args.check:
            return
        baseline.verify_service(37495)
        groups = {}
        for job in plan["batches"]:
            print("Evaluating", job["name"], flush=True)
            trial, artifacts = execute_batch(run, world, job, plan["expected_settings"])
            g = groups.setdefault(job["stage"], dict(cells=[], statuses=[], batches={}))
            g["cells"].extend(trial["cells"])
            g["statuses"].extend(trial["statuses"])
            g["batches"][job["name"]] = artifacts
        summary = dict(cohort=args.cohort, model=plan["model"], scoring=plan["scorer"],
                       timeout_policy="terminal model request APITimeoutError counts as incorrect",
                       stages={})
        for stage, group in groups.items():
            ids = [row["task_id"] for row in group["cells"]]
            subtotal = sum(int(c["reward"]) for c in group["cells"])
            metrics = (collect._metrics(group["cells"], ids) if args.cohort == "full180" else
                       {"tgc":{"success":subtotal,"scored":len(ids),"percent":round(100*subtotal/len(ids),1)},
                        "sgc":None})
            dest = run / (stage + "-trajectories.json")
            collect._write_once(dest, {k:group[k] for k in ("cells","statuses")})
            summary["stages"][stage] = dict(**metrics, batches=group["batches"], trajectories=str(dest))
        collect._write_once(run / "results.json", summary)
        print("Verified", run / "results.json", flush=True)


if __name__ == "__main__":
    main()
