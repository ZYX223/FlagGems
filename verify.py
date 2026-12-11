"""Verify source snapshots locally, optionally against a full Git object store."""

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path


def verify(repo):
    root = Path(__file__).resolve().parent
    with (root / "sources.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    files = set()
    origins = set()
    for row in rows:
        commit = row["commit"]
        source = row["original_path"]
        if not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError(row)
        origin = (commit, source)
        if origin in origins:
            raise ValueError(f"Duplicate source {origin}")
        origins.add(origin)
        pinned = row["file"].startswith("https://")
        if pinned and row["file"] != f"https://github.com/ZYX223/FlagGems/blob/{commit}/{source}":
            raise ValueError(f"Link does not match pinned source {origin}")
        if pinned or repo:
            original = subprocess.check_output(
                ["git", "-C", str(repo or root), "cat-file", "blob", f"{commit}:{source}"]
            )
        if pinned:
            data = original
        else:
            path = (root / row["file"]).resolve()
            if root not in path.parents:
                raise ValueError(row)
            data = path.read_bytes()
            files.add(path)
            if repo and original != data:
                raise ValueError(f"Source mismatch for {origin}")
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Digest mismatch for {origin}")
        ast.parse(data, filename=source)
    actual = set(root.rglob("*.py")) - {root / "verify.py"}
    if not files or files != actual:
        raise ValueError(f"Source inventory mismatch {files ^ actual}")
    pins = json.loads((root / "reproduction.json").read_text(encoding="utf-8"))
    for commit in set(pins.values()):
        if not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError(f"Invalid reproduction commit {commit}")
        if repo:
            subprocess.run(
                ["git", "-C", str(repo), "cat-file", "-e", f"{commit}:src/flag_gems/__init__.py"],
                check=True,
            )
    print(f"Found {len(pins)} configurations and {len(set(pins.values()))} commits")
    print(f"Verified {len(rows)} source records ({len(files)} distinct review files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?", type=Path, help="Optional FlagGems Git checkout")
    verify(parser.parse_args().repo)
