"""Map examples/<example>/config.yaml to the environment variables that src/KAN/config.py reads.

Each key of KEYMAP maps to one variable, with the same names the GP pipeline uses (src/settings.py), so a number in
a KAN example's config means the same as in the GP example's config.  A variable already set in the environment
takes precedence (reported on stderr); a key set to `null` leaves the default.

    python -m src.KAN.settings examples/cartpole4d_kan/config.yaml     # print the variables
"""
from __future__ import annotations

import os
import sys

KEYMAP = [
    # system
    ("system.name", "SYMCLF_CPU_SYSTEM"),
    ("system.box", "SYMCLF_BOX"),
    # the grid stage (src/KAN/lattice.py)
    ("grid.points_per_axis", "SYMCLF_CPU_GRID_POINTS"),
    # the check (src/KAN/deterministic_search.py)
    ("verification.u_max", "SYMCLF_CHECK_RHO"),
    ("verification.b_norm", "SYMCLF_CPU_B_NORM"),
    ("verification.pd_eps", "SYMCLF_CHECK_PD_EPS"),
    ("verification.kappa_min", "SYMCLF_CHECK_KAPPA_MIN"),
    ("verification.b_rel_tol", "SYMCLF_CHECK_B_REL_TOL"),
    ("verification.project_ascent", "SYMCLF_CHECK_PROJECT_ASCENT"),
    ("verification.origin_seeds", "SYMCLF_CHECK_ORIGIN_SEEDS"),
    ("verification.lattice.mesh", "SYMCLF_CPU_LATTICE_MESH"),
    ("verification.lattice.lines", "SYMCLF_CPU_LATTICE_LINES"),
    ("verification.lattice.samples", "SYMCLF_CPU_LATTICE_SAMPLES"),
    ("verification.lattice.random_lines", "SYMCLF_CPU_LATTICE_RANDOM_LINES"),
    ("verification.lattice.random_points", "SYMCLF_CPU_LATTICE_RANDOM_POINTS"),
    ("verification.lattice.seed", "SYMCLF_CPU_LATTICE_SEED"),
    ("verification.kappa_norm", "SYMCLF_CHECK_KAPPA_NORM"),
    # the rule (src/KAN/rule.py): region term, hinge weights and targets
    ("fitness.region_weight", "SYMCLF_FIT_ROA_WEIGHT"),
    ("fitness.region_target", "SYMCLF_FIT_ROA_C_TARGET"),
    ("fitness.hinge.cv_weight", "SYMCLF_CHECK_PEN_CV"),
    ("fitness.hinge.cv_target", "SYMCLF_CHECK_PEN_CV_TARGET"),
    ("fitness.hinge.kappa_weight", "SYMCLF_CHECK_PEN_KAPPA"),
    ("fitness.hinge.kappa_target", "SYMCLF_CHECK_PEN_KAPPA_TARGET"),
    ("fitness.hinge.volume_weight", "SYMCLF_CHECK_PEN_VOL"),
    ("fitness.hinge.volume_target", "SYMCLF_CHECK_PEN_VOL_TARGET"),
    ("fitness.non_pd_kappa_cap", "SYMCLF_CHECK_GATE_KAPPA_CAP"),
    ("fitness.non_pd_weight", "SYMCLF_FIT_NON_PD_WEIGHT"),
    # the KAN (src/KAN/kan_model.py) and the run
    ("kan.width_hidden", "SYMCLF_KAN_WIDTH_HIDDEN"),
    ("kan.grid", "SYMCLF_KAN_GRID"),
    ("kan.k", "SYMCLF_KAN_K"),
    ("kan.v_form", "SYMCLF_KAN_V_FORM"),
    ("kan.seed", "SYMCLF_KAN_SEED"),
    ("kan.max_hours", "SYMCLF_KAN_MAX_HOURS"),
    ("kan.slsqp_workers", "SYMCLF_KAN_SLSQP_WORKERS"),
    # coordinates of the KAN parameters (src/KAN/parameters.py)
    ("kan.cma.dormant_reach", "SYMCLF_KAN_CMA_DORMANT_REACH"),
    ("kan.cma.residual", "SYMCLF_KAN_CMA_RESIDUAL"),
    # the trainer (src/KAN/exact_train.py)
    ("kan.exact.start", "SYMCLF_KAN_X_START"),
    ("kan.exact.scale_other", "SYMCLF_KAN_X_SCALE_OTHER"),
    ("kan.exact.grid2", "SYMCLF_KAN_X_GRID2"),
    ("kan.exact.max_steps", "SYMCLF_KAN_X_MAX_STEPS"),
    ("kan.exact.history", "SYMCLF_KAN_X_HISTORY"),
    ("kan.exact.step0", "SYMCLF_KAN_X_STEP0"),
    ("kan.exact.step_max", "SYMCLF_KAN_X_STEP_MAX"),
    ("kan.exact.max_line_search", "SYMCLF_KAN_X_MAX_LS"),
    ("kan.exact.c1", "SYMCLF_KAN_X_C1"),
    ("kan.exact.c2", "SYMCLF_KAN_X_C2"),
    ("kan.exact.eps", "SYMCLF_KAN_X_EPS"),
    ("kan.exact.lbfgs", "SYMCLF_KAN_X_LBFGS"),
    ("kan.exact.scale_move", "SYMCLF_KAN_X_SCALE_MOVE"),
    ("kan.exact.bundle", "SYMCLF_KAN_X_BUNDLE"),
    ("kan.exact.bundle_checks", "SYMCLF_KAN_X_BUNDLE_CHECKS"),
    ("kan.exact.bundle_gamma", "SYMCLF_KAN_X_BUNDLE_GAMMA"),
    ("kan.exact.bundle_m", "SYMCLF_KAN_X_BUNDLE_M"),
    ("kan.exact.bundle_tol", "SYMCLF_KAN_X_BUNDLE_TOL"),
    ("kan.exact.vol_tau", "SYMCLF_KAN_X_VOL_TAU"),
    ("kan.exact.screen", "SYMCLF_KAN_X_SCREEN"),
    ("kan.exact.hjb_weight", "SYMCLF_KAN_X_HJB_WEIGHT"),
    ("kan.exact.hjb_target", "SYMCLF_KAN_X_HJB_TARGET"),
]


def _get(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _text(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ",".join(repr(float(v)) if isinstance(v, float) else str(v) for v in value)
    return str(value)


def variables(config_path):
    """[(key, variable, value text)] for every key of KEYMAP set (not null) in the file."""
    import yaml

    with open(config_path) as handle:
        cfg = yaml.safe_load(handle)
    out = []
    for key, var in KEYMAP:
        value = _get(cfg, key)
        if value is not None:
            out.append((key, var, _text(value)))
    return out


def apply(config_path, environ=None, quiet=False):
    """Write the variables into `environ` (default os.environ); a variable already set there is kept.
    Returns [(key, variable, value in effect)]."""
    environ = os.environ if environ is None else environ
    applied = []
    for key, var, text in variables(config_path):
        if var in environ and environ[var] != text:
            if not quiet:
                print(f"settings: {var}={environ[var]} from the environment wins over {key}: {text}", file=sys.stderr)
            applied.append((key, var, environ[var]))
            continue
        environ[var] = text
        applied.append((key, var, text))
    return applied


if __name__ == "__main__":
    for key, var, text in variables(sys.argv[1]):
        print(f"{key:36s} {var:36s} {text}")
