"""Fetch what the benchmark needs besides the pixi environment, into vendor/:

* the PyMC model catalogue (the PyMC models and their data), at a pinned commit;
* BridgeStan's sources with Stan and Stan Math, at a pinned commit, given the stanc of
  the environment's CmdStan, and built once (its own objects and TBB), so that a
  model's compile time in the benchmark is the model alone.

    python -m bench.setup_vendor
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from bench.paths import BRIDGESTAN, CATALOGUE, VENDOR
from bench.run import worker_env

CATALOGUE_URL = "https://github.com/pymc-devs/pymc-model-catalogue"
CATALOGUE_COMMIT = "4794596181b2971a2a010a407fe1bac851cf50b5"
BRIDGESTAN_URL = "https://github.com/roualdes/bridgestan"
BRIDGESTAN_COMMIT = "0805ef0bc31c7c2945beeb1c418bb2d500cc38fe"


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def checkout(url: str, commit: str, path: Path, submodules=False):
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=path)
        git("remote", "add", "origin", url, cwd=path)
    git("fetch", "-q", "--depth", "1", "origin", commit, cwd=path)
    git("checkout", "-q", "--detach", commit, cwd=path)
    if submodules:
        git("submodule", "update", "-q", "--init", "--recursive", "--depth", "1", cwd=path)
    print(f"{path.relative_to(VENDOR.parent)}: {commit[:12]}")


def stanc() -> Path:
    prefix = Path(os.environ.get("CONDA_PREFIX", sys.prefix))
    for candidate in (
        prefix / "bin" / "cmdstan" / "bin" / "stanc",
        prefix / "Library" / "bin" / "cmdstan" / "bin" / "stanc.exe",
    ):
        if candidate.exists():
            return candidate
    raise SystemExit("no stanc in the environment: is cmdstan installed (pixi install)?")


def build_bridgestan():
    import bridgestan as bs

    bs.set_bridgestan_path(str(BRIDGESTAN))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "warmup.stan"
        src.write_text("parameters { real x; } model { x ~ std_normal(); }\n")
        env = worker_env(Path(tmp))
        os.environ.clear()
        os.environ.update(env)
        print("building BridgeStan (a few minutes, once)...", flush=True)
        model = bs.StanModel(str(src))
        assert model.log_density(np.zeros(1)) == 0.0


def main():
    VENDOR.mkdir(exist_ok=True)
    checkout(CATALOGUE_URL, CATALOGUE_COMMIT, CATALOGUE)
    checkout(BRIDGESTAN_URL, BRIDGESTAN_COMMIT, BRIDGESTAN, submodules=True)
    link = BRIDGESTAN / "bin" / stanc().name
    link.parent.mkdir(exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(stanc())
    build_bridgestan()
    print("ready: `pixi run bench`")


if __name__ == "__main__":
    main()
