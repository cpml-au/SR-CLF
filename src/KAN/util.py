"""Small helpers shared by the KAN scripts: start-up of the worker processes that run the check's SLSQP seeds,
the code-version stamp of a run, and JSON and number formatting."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


# ---------------------------------------------------------------------------------------------
# SLSQP worker processes (spawned; they import numpy and src.KAN only, not JAX)
# ---------------------------------------------------------------------------------------------
def _worker_init(example_dir):
    """Initializer of a worker: one numba thread, the example and repository on sys.path, the numba cache."""
    os.environ["NUMBA_NUM_THREADS"] = "1"
    for path in (example_dir, ROOT):
        if path not in sys.path:
            sys.path.insert(0, path)
    import src.KAN

    src.KAN.apply_numba_cache_dir()
    import src.KAN.deterministic_search  # noqa: F401  (compiled by the warm-up call)


def _worker_warm(prog):
    """Run each SLSQP stage once on a tiny problem so that numba compiles it; returns the worker's pid."""
    from src.KAN import config
    from src.KAN import deterministic_search as ds

    bounds = config.bounds()
    seeds = np.asarray([0.3 * bounds[:, 1]])
    ds._slsqp_pd(prog, 0.0, seeds, bounds, 0.0, 2)
    ds._slsqp_ascent(prog, 0.0, seeds, bounds, 0.0, 2)
    ds._slsqp_rate(prog, 0.0, seeds, bounds, 0.0, config.RHO, config.GAMMA1, 2)
    return os.getpid()


# ---------------------------------------------------------------------------------------------
def _json_default(value):
    """json.dump default: numpy scalars and arrays and tuples as plain JSON values, anything else as str."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def _g(value, nd=4):
    """A number in nd significant digits ("None" for None, str() for anything that is not a number)."""
    if value is None:
        return "None"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{v:.{nd}g}"


def _code_version(example_dir):
    """Text stamp of the code: git commit, uncommitted files under src/KAN and the example, and the sha256 of every
    .py, .yaml and .slurm file there (run folders excluded)."""
    lines = []
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--short", "--", "src/KAN", os.path.relpath(example_dir, ROOT)],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()
        lines.append(f"commit {head}")
        lines.append("uncommitted KAN files (git status --short):" + ("\n" + status if status else " none"))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"git: {exc}")
    for folder in (HERE, example_dir):
        for dirpath, _, files in sorted(os.walk(folder)):
            if "runs" in dirpath.split(os.sep) or "__pycache__" in dirpath:
                continue
            for name in sorted(files):
                if name.endswith((".py", ".yaml", ".slurm")):
                    path = os.path.join(dirpath, name)
                    with open(path, "rb") as handle:
                        lines.append(f"sha256 {hashlib.sha256(handle.read()).hexdigest()}  {os.path.relpath(path, ROOT)}")
    return "\n".join(lines) + "\n"
