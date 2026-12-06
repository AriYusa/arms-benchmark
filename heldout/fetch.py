"""Clone a held-out system at its pinned commit and apply its patch, so the clone can always be rebuilt.

    python heldout/fetch.py <id>

Reads heldout/<id>/manifest.json ({"repo", "commit", "subdir", "start"}), clones into heldout/.src/<id>/ (git-ignored),
checks out the commit and applies heldout/<id>/patch.diff if there is one. A clone already at the commit with exactly
the patch applied is left alone; a clone at another commit or with other changes is an error, never overwritten.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HELDOUT_DIR = Path(__file__).resolve().parent


def _git(cwd: Path, *args: str, env: dict | None = None) -> str:
    r = subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {r.stderr.strip()}")
    return r.stdout.strip()


def _tree(clone: Path, patch: Path | None, worktree: bool) -> str:
    """The tree of the pinned commit plus the patch, or of the working tree (ignored files left out)."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git(clone, "read-tree", "HEAD", env=env)
        if worktree:
            _git(clone, "add", "-A", env=env)
        elif patch:
            _git(clone, "apply", "--cached", str(patch), env=env)
        return _git(clone, "write-tree", env=env)


def fetch(id: str, root: Path = HELDOUT_DIR) -> Path:
    manifest = json.loads((root / id / "manifest.json").read_text(encoding="utf-8"))
    clone = root / ".src" / id
    patch = root / id / "patch.diff"
    patch = patch if patch.is_file() and patch.read_text(encoding="utf-8").strip() else None
    if not clone.exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        _git(root, "clone", "-q", "--config", "core.autocrlf=false", manifest["repo"], str(clone))
        _git(clone, "checkout", "-q", manifest["commit"])
        if patch:
            _git(clone, "apply", str(patch))
    head = _git(clone, "rev-parse", "HEAD")
    if head != manifest["commit"]:
        raise RuntimeError(f"{clone} is at commit {head}, not the pinned {manifest['commit']}; remove it to fetch again")
    if _tree(clone, patch, worktree=True) != _tree(clone, patch, worktree=False):
        raise RuntimeError(f"{clone} has changes other than patch.diff; remove it to fetch again")
    return clone / manifest["subdir"]


if __name__ == "__main__":
    print(fetch(sys.argv[1]))
