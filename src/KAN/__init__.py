"""Kolmogorov-Arnold network (KAN) control Lyapunov functions.

The package trains a KAN as a candidate CLF V (exact_train.py), prices it with a numerical check
(deterministic_search.py, lattice.py, rule.py) and turns it into one closed-form formula (distill.py).

On import, NUMBA_CACHE_DIR is pointed at a directory of its own before numba is loaded:
<repository>/.numba_cache/kan_<system>_n<N>_m<M>_<b-norm>_H<H>_G<G>_k<k>.  Numba's disk cache is keyed on the
source and the argument types, not on module globals such as the KAN's widths, so every system and KAN shape
gets a separate directory.  SYMCLF_KAN_NUMBA_CACHE_DIR overrides the location (for example a node-local disk).

Config keys: system.name, verification.b_norm, kan.width_hidden, kan.grid, kan.k.
"""
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_os.path.dirname(_HERE))   # repository root


def _dims(system):
    """(N_STATES, N_INPUTS) of systems/<system>.py (the example folder must be on sys.path), or None."""
    import importlib

    try:
        module = importlib.import_module("systems." + system)
        return int(module.N_STATES), int(module.N_INPUTS)
    except Exception:  # noqa: BLE001
        return None


def cache_tag():
    """Name of the cache directory for the system, b-norm and KAN shape set in the environment."""
    env = _os.environ
    system = env.get("SYMCLF_CPU_SYSTEM", "cartpole4d") or "cartpole4d"
    b_norm = env.get("SYMCLF_CPU_B_NORM", "l1") or "l1"
    dims = _dims(system)
    shape = "H{}_G{}_k{}".format(env.get("SYMCLF_KAN_WIDTH_HIDDEN", "8") or "8",
                                 env.get("SYMCLF_KAN_GRID", "6") or "6", env.get("SYMCLF_KAN_K", "3") or "3")
    return "kan_{}_{}_{}_{}".format(system, "n{}_m{}".format(*dims) if dims else "nx_mx", b_norm, shape)


def apply_numba_cache_dir():
    """Set NUMBA_CACHE_DIR (and reload numba's configuration if numba is already imported); returns the directory."""
    global CACHE_DIR, TAG
    TAG = cache_tag()
    CACHE_DIR = _os.environ.get("SYMCLF_KAN_NUMBA_CACHE_DIR") or _os.path.join(_ROOT, ".numba_cache", TAG)
    _os.environ["NUMBA_CACHE_DIR"] = CACHE_DIR
    _os.makedirs(CACHE_DIR, exist_ok=True)
    if "numba" in _sys.modules:
        _sys.modules["numba"].config.reload_config()
    return CACHE_DIR


TAG = ""
CACHE_DIR = ""
apply_numba_cache_dir()
