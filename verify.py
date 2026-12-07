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
        path = (root / row["file"]).resolve()
        commit = row["commit"]
        source = row["original_path"]
        if root not in path.parents or not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError(row)
        origin = (commit, source)
        if origin in origins:
            raise ValueError(f"Duplicate source {origin}")
        origins.add(origin)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Digest mismatch for {path}")
        if path not in files:
            ast.parse(data, filename=str(path))
            files.add(path)
        if repo:
            original = subprocess.check_output(
                ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{source}"]
            )
            if original != data:
                raise ValueError(f"Source mismatch for {origin}")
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
    print(f"Verified {len(files)} files and {len(rows)} source records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?", type=Path, help="Optional FlagGems Git checkout")
    verify(parser.parse_args().repo)
