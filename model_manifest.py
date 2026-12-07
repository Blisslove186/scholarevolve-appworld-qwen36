"""Hash a local Qwen snapshot against the exact public Hugging Face revision."""

from __future__ import annotations

import argparse
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import urlopen

from appworld_qwen36 import MODEL, MODEL_REVISION, write_json


def verify_snapshot(root: Path) -> dict:
    url = f"https://huggingface.co/api/models/{MODEL}/tree/{MODEL_REVISION}?recursive=true"
    with urlopen(url, timeout=30) as response:
        listing = json.load(response)
    members = [item for item in listing if item["type"] == "file"]
    if sum(row["path"].endswith(".safetensors") for row in members) != 15:
        raise ValueError("The public revision did not list exactly 15 shards.")
    verified = []
    for entry in members:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unexpected model asset path.")
        source = root / relative
        if source.stat().st_size != entry["size"]:
            raise ValueError(f"Size mismatch: {relative}")
        content_hash = sha256()
        if entry.get("lfs"):
            git_blob = None
        else:
            git_blob = sha1(f"blob {entry['size']}\0".encode())
        with source.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                content_hash.update(chunk)
                if git_blob is not None:
                    git_blob.update(chunk)
        digest = content_hash.hexdigest()
        if git_blob is None:
            matches = digest == entry["lfs"]["oid"].removeprefix("sha256:")
        else:
            matches = git_blob.hexdigest() == entry["oid"]
        if not matches:
            raise ValueError(f"Content mismatch for pinned revision: {relative}")
        print(f"Verified {entry['path']}", flush=True)
        verified.append({"path": entry["path"], "size": entry["size"], "sha256": digest})
    return {"model": MODEL, "revision": MODEL_REVISION, "files": verified}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify_snapshot(args.model_dir.resolve())
        if args.out.exists():
            if json.loads(args.out.read_text(encoding="utf-8")) != result:
                raise ValueError("The existing model manifest differs from this snapshot.")
        else:
            write_json(args.out, result)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
