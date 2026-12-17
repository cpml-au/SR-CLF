"""Packs a KAN state into the arrays evaluated by the numba evaluators of src/KAN/evalkan.py.

program_arrays(state, constants, n_states) returns (opcodes, operands, literals, n_ops, parameters), the
argument tuple that the checker passes to every evaluator call:

    opcodes    int64  [form (0 plain, 1 nolinear), H, NI, NS, n]
    operands   int64  [0] (unused)
    literals   float  the knots: layer 1 node by node, then layer 2 node by node (NI + 1 each)
    n_ops      int    H
    parameters float  T1 (n, H, NI, 4) | sb1 (n, H) | ss1 (n, H) | T2 (H, NI, 4) | sb2 (H) | ss2 (H)
                      | silu series at 0 (NS + 1) | at every h0_j (H, NS + 1) | h0 (H) | phi2'(h0) (H)
                      | silu(h0) (H) | silu'(h0) (H)

`state` is a kan_model state dict or the path of a saved one.  `constants` is accepted for interface
compatibility with src/CPU/encode.py and ignored: all KAN parameters are in the state.  The Taylor tables and
the constants at the origin come from kan_model.derived.

Config keys: kan.width_hidden, kan.grid, kan.k (the shape the evaluators are compiled for).
"""
from __future__ import annotations

import numpy as np

from src.KAN import config, kan_model


def program_arrays(state, constants=None, n_states=None):
    """(opcodes, operands, literals, n_ops, parameters) of one KAN state."""
    if isinstance(state, str):
        state = kan_model.load_state(state)
    width = state["width"]
    n, H = int(width[0]), int(width[1])
    k, G = int(state["k"]), int(state["G"])
    if (H, G, k) != (config.KAN_H, config.KAN_G, config.KAN_K) or len(width) != 3 or width[2] != 1:
        raise ValueError(f"KAN shape {width}, G {G}, k {k} != the compiled [n, {config.KAN_H}, 1], "
                         f"G {config.KAN_G}, k {config.KAN_K}")
    if n_states is not None and n != int(n_states):
        raise ValueError(f"KAN input width {n} != n_states {n_states}")
    ni = G + 2 * k
    ns = kan_model.SILU_TERMS
    d = kan_model.derived(state)
    l1, l2 = state["layers"]
    literals = np.ascontiguousarray(np.concatenate([l1["grid"].ravel(), l2["grid"].ravel()]), dtype=np.float64)
    parameters = np.ascontiguousarray(np.concatenate([
        d["T1"].ravel(), l1["sb"].ravel(), l1["ss"].ravel(),
        d["T2"][:, 0].ravel(), l2["sb"][:, 0], l2["ss"][:, 0],
        d["c0"], d["ch0"].ravel(), d["h0"], d["phi2p_h0"], d["silu_h0"], d["silu_d1_h0"],
    ]), dtype=np.float64)
    want_lit = n * (ni + 1) + H * (ni + 1)
    want_par = n * H * ni * 4 + 2 * n * H + H * ni * 4 + 2 * H + (ns + 1) + H * (ns + 1) + 4 * H
    if literals.size != want_lit or parameters.size != want_par:
        raise ValueError(f"packed sizes {literals.size}/{parameters.size} != {want_lit}/{want_par}")
    form = 0 if state["v_form"] == "plain" else 1
    opcodes = np.asarray([form, H, ni, ns, n], dtype=np.int64)
    operands = np.zeros(1, dtype=np.int64)
    return opcodes, operands, literals, int(H), parameters
