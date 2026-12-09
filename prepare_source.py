"""Recreate the experiment checkout on top of the pinned official ScholarEvolve release."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess


UPSTREAM = "https://github.com/UCSB-NLP-Chang/ScholarEvolve.git"
REVISION = "3ff3c73ac4849f0693a11e64a27e4048f5743bb7"
HERE = Path(__file__).resolve().parent
RUNNER_PATCH = HERE / "patches" / "scholarevolve-appworld-runner.patch"
FILES = (
    "appworld_qwen36.py", "devcheck.py", "protocol.py", "model_manifest.py",
    "expansion_collect.py", "expansion_plan.py", "expansion_run.py", "run-expanded-in-docker.sh",
    "configs/appworld_initial_qwen36.json", "configs/appworld_initial_spec.json",
)


def git(directory: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-C", str(directory), *args],
        check=True, text=True, stdout=subprocess.PIPE,
    )
    return result.stdout.strip()


def prepare(directory: Path, source: str) -> None:
    if directory.exists():
        raise ValueError(f"Destination already exists: {directory}")
    directory.mkdir(parents=True)
    git(directory, "init", "--quiet")
    git(directory, "remote", "add", "origin", UPSTREAM)
    git(directory, "fetch", "--quiet", "--depth", "1", source, REVISION)
    git(directory, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    if git(directory, "rev-parse", "HEAD") != REVISION:
        raise ValueError("Unexpected upstream commit.")
    git(directory, "apply", "--check", str(RUNNER_PATCH))
    git(directory, "apply", str(RUNNER_PATCH))
    for name in FILES:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with (HERE / name).open("rb") as source_file, target.open("xb") as target_file:
            shutil.copyfileobj(source_file, target_file)
    shutil.copytree(HERE / "repair", directory / "repair",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with (HERE / "README.md").open("rb") as source_file, (directory / "APPWORLD_QWEN36.md").open("xb") as target_file:
        shutil.copyfileobj(source_file, target_file)
    print(f"Prepared {directory} from {REVISION}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", default=UPSTREAM, help="Optional local mirror of the pinned upstream.")
    args = parser.parse_args()
    try:
        prepare(args.out.resolve(), args.source)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
