"""Replay the archived Amazon checkout prefixes without a model or GPU."""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from importlib.metadata import version
from pathlib import Path


ARCHIVE = "runs/expanded-qwen36/challenge/combined_trial.json"
ARCHIVE_HASH = "861a8678cec753cb903e8ef2a436b4eb3e59dfa8b3dfa4f025480e65ecbd3cd8"
CASE = {
    "5238afc_2": (18, 119, 120, "dbe04d7b8b0d1d1069cc02bd732dc7be8553d12c20d295978958bff25165501d"),
    "4242c97_1": (22, 189, 192, "aacc12385d11fd9fc8cab734e3227963f7de26edf75fb0df280d1e45d0c016cb"),
}
EXPECTED_PRODUCT = {"5238afc_2": 2515, "4242c97_1": 223}
ALLOWED_CALLS = {
    "print", "apis.api_docs.show_app_descriptions", "apis.api_docs.show_api_descriptions",
    "apis.api_docs.show_api_doc", "apis.supervisor.show_account_passwords",
    "apis.supervisor.show_payment_cards", "apis.supervisor.show_addresses",
    "apis.amazon.login", "apis.amazon.show_cart", "apis.amazon.delete_product_from_cart",
    "apis.amazon.add_product_to_cart", "apis.amazon.show_payment_cards",
    "apis.amazon.show_addresses", "apis.amazon.search_products", "apis.amazon.show_product",
    "apis.amazon.place_order",
}
ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Call, ast.Name, ast.keyword, ast.Constant, ast.Attribute,
    ast.Load, ast.Assign, ast.Store, ast.For, ast.List,
)


def validated_prefix(base, task_id):
    final_step, _, _, expected_hash = CASE[task_id]
    raw = (base / ARCHIVE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_HASH:
        raise ValueError("Historical trajectory archive has changed")
    task = next(item for item in json.loads(raw)["statuses"] if item["task_id"] == task_id)
    codes = [step["code"] for step in task["trajectory"][:final_step]]
    if hashlib.sha256(json.dumps(codes).encode()).hexdigest() != expected_hash:
        raise ValueError("Historical trajectory prefix has changed")
    for code in codes:
        for node in ast.walk(ast.parse(code)):
            if not isinstance(node, ALLOWED_NODES):
                raise ValueError("Unexpected syntax in the archived prefix")
            if isinstance(node, ast.Call) and ast.unparse(node.func) not in ALLOWED_CALLS:
                raise ValueError("Unexpected call in the archived prefix")
    return codes


def observe_checkout(world, code, card, error_stack):
    amazon = world.models.amazon
    before = (amazon.Order.size(), amazon.OrderItem.size())
    error_stack.clear()
    observation = world.execute(code)
    after = (amazon.Order.size(), amazon.OrderItem.size())
    response = re.search(r"Response status code is (\d+):", observation)
    order_id = None
    if not observation.startswith("Execution failed"):
        order_id = json.loads(observation).get("order_id")
    items = amazon.OrderItem.find_all(order_id=order_id) if order_id is not None else []
    checkout_message = "The payment card has expired."
    return {
        "payment_card_id": card,
        "http_error_status": int(response.group(1)) if response else None,
        "expired_payment_card": checkout_message in observation,
        "date_comparison_error": "compare offset-naive and offset-aware" in observation,
        "date_write_error": "Datetime values must have timezone information" in observation,
        "execution_failed": observation.startswith("Execution failed"),
        "order_id": order_id,
        "orders_delta": after[0] - before[0],
        "order_items_delta": after[1] - before[1],
        "linked_items": len(items),
        "product_quantities": {item.product_id: item.ordered_quantity for item in items},
        "linked_items_with_delivery_time": sum(item.expected_delivery_at is not None for item in items),
        "error_stack": list(error_stack),
    }


def replay(base, task_id, config):
    codes = validated_prefix(base, task_id)
    allowed_config = {"raise_on_extra_parameters", "raise_on_unsafe_execution",
                      "raise_on_unsafe_syntax", "random_seed"}
    settings = json.loads(config.read_bytes())["appworld_config"]
    if set(settings) != allowed_config or not all(settings[key] is True for key in allowed_config - {"random_seed"}):
        raise ValueError("Historical AppWorld execution settings differ from the expected probe settings")
    from appworld import AppWorld, update_root
    from appworld import environment

    original_traceback = environment.get_stack_trace_from_exception
    error_stack = []

    def capture_traceback(error, *args, **kwargs):
        original_error = error
        seen = set()
        while error is not None and id(error) not in seen:
            seen.add(id(error))
            error_stack.extend({"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                               for frame in traceback.extract_tb(error.__traceback__))
            error = error.__cause__ or error.__context__
        return original_traceback(original_error, *args, **kwargs)

    with tempfile.TemporaryDirectory(prefix="amazon-checkout-") as directory:
        root = Path(directory)
        (root / "data").symlink_to(base / "appworld-data/data", target_is_directory=True)
        update_root(str(root))
        final, expired_card, current_card, _ = CASE[task_id]
        environment.get_stack_trace_from_exception = capture_traceback
        try:
            with AppWorld(task_id=task_id, experiment_name="checkout-replay", **settings) as world:
                simulated_time = world.task.datetime.isoformat()
                earlier_error_steps = [
                    index for index, code in enumerate(codes[:-2], 1)
                    if world.execute(code).startswith("Execution failed")
                ]
                expired = observe_checkout(world, codes[-2], expired_card, error_stack)
                valid = observe_checkout(world, codes[-1], current_card, error_stack)
        finally:
            environment.get_stack_trace_from_exception = original_traceback
    expected_qty = valid["product_quantities"].get(EXPECTED_PRODUCT[task_id])
    return {"task_id": task_id, "task_datetime": simulated_time, "appworld_config": settings,
            "sqlmodel": version("sqlmodel"), "sqlalchemy": version("sqlalchemy"),
            "earlier_error_steps": earlier_error_steps,
            "expired": {"step": final - 1, **expired},
            "valid": {"step": final, "expected_product_quantity_is_two": expected_qty == 2, **valid}}


def run_probes(base):
    repair = base / "repairs/appworld-dependencies-v1"
    plan = json.loads((repair / "runs/full180/plan.json").read_bytes())
    config = next(item["archived_config"] for item in plan["batches"] if item["name"] == "delta-challenge")
    config = Path(config).parent / "trial1/runner_config.json"
    image = (base / "logs/docker-image-id.txt").read_text().strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Original Docker image ID is invalid")
    probe_source = Path(__file__).read_bytes()
    results = {}
    for mode, install in (("original", base), ("repaired", repair)):
        results[mode] = {}
        for task_id in CASE:
            command = [
                "docker", "run", "--rm", "-i", "--pull", "never", "--network", "none",
                "--read-only", "--tmpfs", "/tmp:rw,exec,size=1g", "--cpus", "1", "--memory", "4g",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", f"{os.getuid()}:{os.getgid()}", "--env", "NVIDIA_VISIBLE_DEVICES=void",
                "--env", "HOME=/tmp", "--env", "APPWORLD_CACHE=/tmp/cache",
                "--env", "PYTHONDONTWRITEBYTECODE=1",
                "--mount", f"type=bind,src={base},dst={base},readonly", "--workdir", "/tmp",
                "--entrypoint", str(install / "env-appworld/bin/python"), image,
                "-B", "-u", "-", str(base), "--replay", task_id, "--config", str(config),
            ]
            completed = subprocess.run(command, input=probe_source, capture_output=True, timeout=120)
            if completed.returncode:
                # Child output can contain raw model observations or API credentials.
                trail = completed.stderr.decode(errors="replace").splitlines()
                kinds = [m.group() for line in trail if (m := re.match(r"^(\w+Error|Exception):", line))]
                raise RuntimeError(f"{task_id} in {mode}: CPU Docker replay failed ({kinds})")
            row = json.loads(completed.stdout.strip().splitlines()[-1])
            results[mode][task_id] = row
            print(json.dumps({"environment": mode, **row}), flush=True)
    return {"archive_sha256": ARCHIVE_HASH, "probe_sha256": hashlib.sha256(probe_source).hexdigest(),
            "gpu_requested": False, "model_requests": 0, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--replay", choices=tuple(CASE), help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.replay:
        print(json.dumps(replay(args.base, args.replay, args.config)))
        return
    if not args.out or args.out.exists():
        parser.error("--out must point to a new report")
    report = run_probes(args.base)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
