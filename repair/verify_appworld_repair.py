"""Exercise saved-state and timestamp regressions in fresh, disposable AppWorld 0.2 worlds."""

import argparse
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
from uuid import uuid4


TASKS = {"amazon_order": "23d431c_2", "venmo_verification": "7238049_1", "native_grading": "5a83b05_1"}
PACKAGES = {
    "original": {"sqlmodel": "0.0.50", "sqlalchemy": "2.1.10"},
    "repaired": {"sqlmodel": "0.0.44", "sqlalchemy": "2.0.52"},
}


def execute(world, code):
    result = str(world.execute(code)).strip()
    if result.startswith(("Execution failed", "Traceback")):
        if "Datetime values must have timezone information" in result:
            raise ValueError("datetime_write_error")
        if "can't compare offset-naive and offset-aware datetimes" in result:
            raise ValueError("datetime_comparison_error")
        # Raw tracebacks can include simulated passwords, verification codes or API tokens.
        raise ValueError("unexpected_appworld_execution_failure")
    return result


def login(world, app):
    execute(world, f"""
profile = apis.supervisor.show_profile()
password = next(p['password'] for p in apis.supervisor.show_account_passwords() if p['account_name'] == {app!r})
token = apis.{app}.login(username=profile['email'], password=password)['access_token']
""")


def amazon_order(world):
    login(world, "amazon")
    before = world.models.amazon.OrderItem.size()
    execute(world, "apis.amazon.add_product_to_cart(product_id=2498, access_token=token, quantity=1, clear_cart_first=True)")
    order_id = int(execute(world, """
result = apis.amazon.place_order(payment_card_id=348, address_id=155, access_token=token)
print(result['order_id'])
"""))
    items = world.models.amazon.OrderItem.find_all(order_id=order_id)
    world.save()
    return {
        "one_new_order_item": world.models.amazon.OrderItem.size() == before + 1,
        "item_linked_to_returned_order": len(items) == 1 and items[0].product_id == 2498,
        "delivery_time_saved": len(items) == 1 and items[0].expected_delivery_at is not None,
    }


def venmo_verification(world):
    email = execute(world, """
profile = apis.supervisor.show_profile()
print(profile['email'])
""")
    users = world.models.venmo.User
    if users.find_one(email=email) is not None:
        raise ValueError("unexpected_existing_venmo_account")
    execute(world, """
apis.venmo.signup(first_name=profile['first_name'], last_name=profile['last_name'],
                 email=profile['email'], password='RepairProbe7!')
""")
    was_unverified = users.find_one(email=email).verified is False
    login(world, "gmail")
    # This fixture creates a real verification message in the user's simulated Gmail inbox.
    body = execute(world, "print(apis.gmail.show_email(email_id=20868, access_token=token)['body'])")
    match = re.search(r"verification code is:\s*([a-zA-Z0-9]+)", body, flags=re.IGNORECASE)
    if match is None:
        raise ValueError("verification_code_fixture_missing")
    code = match.group(1)
    execute(world, f"apis.venmo.verify_account(email=profile['email'], verification_code={code!r})")
    verified = users.find_one(email=email)
    return {"account_was_unverified": was_unverified, "account_is_verified": verified.verified is True}


def native_grading(world):
    login(world, "file_system")
    count = int(execute(world, """
paths = apis.file_system.show_directory(directory_path='~/downloads', entry_type='files', access_token=token)
pdfs = [path for path in paths if path.endswith('.pdf')]
print(len(pdfs))
"""))
    if count < 1:
        raise ValueError("expected_pdf_fixture_missing")
    execute(world, """
for path in pdfs:
    apis.file_system.delete_file(file_path=path, access_token=token)
apis.supervisor.complete_task()
""")
    world.save()
    db = Path(world.output_db_home_path_on_disk)
    counters = json.loads((db / "model_hashes.json").read_bytes())
    return {
        "completed": world.task_completed(),
        "file_mutation_counter_persisted": any(counters.get("file_system", {}).values()),
    }


def grade_saved_state(task, experiment, rule):
    # Use a fresh interpreter to match ScholarEvolve's post-worker, on-disk grading boundary.
    process = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--grade-state", task, experiment, rule],
        capture_output=True, text=True, check=True,
    )
    return json.loads(process.stdout.strip().splitlines()[-1])


def grade_task(task, experiment, rule):
    from appworld import update_root
    from appworld.collections import models
    from appworld.evaluator import evaluate_task

    update_root(os.environ["APPWORLD_ROOT"])
    if rule == "zero_fallback":
        method = models.ModelCollectionPair._changed_model_names
        source = textwrap.dedent(inspect.getsource(method))
        old = "if start_model_hashes[candidate_model_name] == end_model_hashes[candidate_model_name]:"
        new = "if start_model_hashes[candidate_model_name] and start_model_hashes[candidate_model_name] == end_model_hashes[candidate_model_name]:"
        if source.count(old) != 1:
            raise RuntimeError("Unrecognized AppWorld scorer")
        namespace = {}
        exec(source.replace(old, new), vars(models), namespace)
        models.ModelCollectionPair._changed_model_names = namespace[method.__name__]
    elif rule != "native":
        raise ValueError("Unknown scoring rule")
    grade = evaluate_task(task, experiment_name=experiment, save_report=False)
    return {"success": grade.success, "passed": len(grade.passes), "failed": len(grade.failures)}


def evaluate_control(name, task, check):
    from appworld import AppWorld
    from appworld.evaluator import CachedDBHandler

    experiment = "repair-verification-" + uuid4().hex
    row = {"task_id": task}
    try:
        with AppWorld(task_id=task, experiment_name=experiment, random_seed=100,
                      raise_on_unsafe_execution=True, raise_on_unsafe_syntax=True,
                      raise_on_extra_parameters=True) as world:
            row["checks"] = check(world)
        if name == "native_grading":
            grade = grade_saved_state(task, experiment, "native")
            row["checks"]["native_grader_passed"] = grade["success"]
            row["passed_assertions"] = grade["passed"]
            row["failed_assertions"] = grade["failed"]
            fallback = grade_saved_state(task, experiment, "zero_fallback")
            row["checks"]["fallback_grader_passed"] = fallback["success"]
            row["fallback_passed_assertions"] = fallback["passed"]
            row["fallback_failed_assertions"] = fallback["failed"]
        row["passed"] = all(row["checks"].values())
    except ValueError as error:
        row["passed"] = False
        row["error"] = str(error) if error.args in [
            ("datetime_write_error",), ("datetime_comparison_error",),
            ("unexpected_appworld_execution_failure",), ("unexpected_existing_venmo_account",),
            ("verification_code_fixture_missing",), ("expected_pdf_fixture_missing",),
        ] else type(error).__name__
    finally:
        CachedDBHandler.reset()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--environment", choices=PACKAGES, default="repaired")
    args = parser.parse_args()
    receipt = {
        "environment": args.environment,
        "versions": {name: version(name) for name in ("appworld", "sqlmodel", "sqlalchemy")},
        "data_version": (args.data / "version.txt").read_text().strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if receipt["data_version"] != "0.2.0" or any(
        receipt["versions"][package] != expected for package, expected in PACKAGES[args.environment].items()
    ):
        raise ValueError("Incorrect fixture data or package versions")
    with TemporaryDirectory(prefix="appworld-verification-") as directory:
        root = Path(directory)
        (root / "data").symlink_to(args.data.resolve(), target_is_directory=True)
        os.environ["APPWORLD_ROOT"] = str(root)
        from appworld import update_root
        update_root(str(root))
        controls = {name: evaluate_control(name, TASKS[name], check)
                    for name, check in (("amazon_order", amazon_order),
                                        ("venmo_verification", venmo_verification),
                                        ("native_grading", native_grading))}
    receipt["controls"] = controls
    receipt["all_controls_passed"] = all(row["passed"] for row in controls.values())
    if args.environment == "original":
        passed = (
            controls["amazon_order"].get("error") == "datetime_write_error"
            and controls["native_grading"].get("checks") == {
                "completed": True, "file_mutation_counter_persisted": False, "native_grader_passed": False,
                "fallback_grader_passed": True,
            }
        )
        receipt["original_expectation_scope"] = "Amazon and persisted-state grading regressions. Venmo is reported independently; an unmodified archived prefix also succeeded in an isolated original-environment replay."
    else:
        passed = receipt["all_controls_passed"]
    receipt["matches_expected_behavior"] = passed
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    with args.receipt.open("x", encoding="utf-8") as stream:
        stream.write(raw)
    print(raw, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--grade-state"] and len(sys.argv) == 5:
        print(json.dumps(grade_task(*sys.argv[2:])))
    else:
        sys.exit(main())
