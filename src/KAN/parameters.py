"""Search coordinates of a KAN [n, H, 1] and the fitness of a scaled KAN.

quadratic_L_kan builds the KAN equal to sum_j (L_j . x)^2 (the start V = x'x for L = I).  full_pack and
full_unpack convert between a KAN state and its parameter vector theta = (layer-1 spline coefficients, layer-2
spline coefficients, layer-1 silu weights, layer-2 silu weights); the spline scales stay fixed at 1.

build_map gives theta = theta0 + T z, with z the coordinates a trainer moves.  For every edge, 4 coordinates are
the cubic polynomial on that edge, c_d (y/scale)^d for d = 0..3 (d = 0 is left out on layer 2, where a constant
cancels in W = KAN - KAN(0)); the remaining spline directions of the edge (an orthonormal complement of the cubics)
are scaled by `residual`; every silu weight is one coordinate of size 1.  Layer-1 edges use scale box_i and size
box_i; layer-2 edges use scale reach_j and size reach_j^2, with reach_j the natural range of hidden unit j.

fitness_at_scale prices sV from the numbers of one check of V, using how the rule's inputs scale with s.

Config keys (read by the trainer): kan.cma.residual, kan.cma.dormant_reach, kan.width_hidden, kan.grid, kan.k,
kan.v_form.
"""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


# ---------------------------------------------------------------------------------------------
# KAN states and parameter vectors
# ---------------------------------------------------------------------------------------------
def quadratic_L_kan(L, H, G, box, k, v_form, margin=2.0, dormant_reach=0.1, grid2_halfrange=None):
    """The KAN [n, H, 1] equal to sum_j (L_j . x)^2 (L: r x n, r <= H).  Layer-1 edges are the lines L_ji x_i and
    layer-2 edges y^2, both exact in cubic splines (Marsden's identity).  Layer-2 grids span +-margin x reach_j,
    reach_j = sum_i |L_ji| box_i, so the hidden values stay inside the grid while the slopes grow up to margin-fold;
    hidden units j >= r are zero (coef 0) on a grid of +-margin x dormant_reach.  grid2_halfrange: every layer-2
    grid on +-grid2_halfrange instead (training mixes the inputs in a hidden unit, so its range is not tied to the
    input it starts from)."""
    from src.KAN import kan_model

    L = np.atleast_2d(np.asarray(L, dtype=float))
    r, n = L.shape
    box = np.asarray(box, dtype=float)
    g1 = kan_model.extend_grid(np.stack([np.linspace(-b, b, G + 1) for b in box]), k)
    greville1 = np.stack([[np.mean(g1[i, m + 1:m + k + 1]) for m in range(G + k)] for i in range(n)])
    coef1 = np.zeros((n, H, G + k))
    for j in range(r):
        for i in range(n):
            coef1[i, j] = L[j, i] * greville1[i]
    reach = np.abs(L) @ box
    g2 = np.zeros((H, G + 1))
    for j in range(H):
        rj = reach[j] if (j < r and reach[j] > 0.0) else dormant_reach
        half = margin * rj if grid2_halfrange is None else float(grid2_halfrange)
        g2[j] = np.linspace(-half, half, G + 1)
    g2 = kan_model.extend_grid(g2, k)
    coef2 = np.zeros((H, 1, G + k))
    for j in range(r):
        t = g2[j]
        for m in range(G + k):
            coef2[j, 0, m] = (t[m + 1] * t[m + 2] + t[m + 1] * t[m + 3] + t[m + 2] * t[m + 3]) / 3.0
    layers = [{"grid": g1, "coef": coef1, "sb": np.zeros((n, H)), "ss": np.ones((n, H))},
              {"grid": g2, "coef": coef2, "sb": np.zeros((H, 1)), "ss": np.ones((H, 1))}]
    return {"layers": layers, "k": int(k), "G": int(G), "width": [n, H, 1], "v_form": v_form}


def full_pack(state):
    """The parameter vector theta of a KAN state: (coef1, coef2, sb1, sb2), flattened."""
    l1, l2 = state["layers"]
    return np.concatenate([l1["coef"].ravel(), l2["coef"].ravel(), l1["sb"].ravel(), l2["sb"].ravel()])


def full_unpack(base, theta, scale=1.0):
    """The base KAN with (coef1, coef2, sb1, sb2) replaced; scale multiplies the output (coef2 and sb2)."""
    l1, l2 = base["layers"]
    s1, s2, s3 = l1["coef"].size, l2["coef"].size, l1["sb"].size
    theta = np.asarray(theta, dtype=float)
    coef1 = theta[:s1].reshape(l1["coef"].shape)
    coef2 = theta[s1:s1 + s2].reshape(l2["coef"].shape) * scale
    sb1 = theta[s1 + s2:s1 + s2 + s3].reshape(l1["sb"].shape)
    sb2 = theta[s1 + s2 + s3:].reshape(l2["sb"].shape) * scale
    return dict(base, layers=[dict(l1, coef=coef1, sb=sb1), dict(l2, coef=coef2 * 1.0, sb=sb2, ss=l2["ss"])])


def _poly_columns(t, k, scale):
    """(4, n_coef): the spline coefficients of (y/scale)^d, d = 0..3, on the knots t (polar forms of the k = 3
    inner knots of every basis function: 1, their mean, the mean of their pair products, their product)."""
    if k != 3:
        raise ValueError("kan.cma.mode poly/full: cubic splines (k = 3) only")
    nc = len(t) - 1 - k
    cols = np.empty((4, nc))
    for m in range(nc):
        a, b, c = t[m + 1], t[m + 2], t[m + 3]
        cols[0, m] = 1.0
        cols[1, m] = (a + b + c) / 3.0 / scale
        cols[2, m] = (a * b + a * c + b * c) / 3.0 / scale ** 2
        cols[3, m] = a * b * c / scale ** 3
    return cols


def build_map(base, box, margin, residual, reach=None):
    """(theta0, T, names) of the search coordinates: theta = theta0 + T z (see the module docstring).
    reach: the natural range of every hidden unit's values (default: the layer-2 grid's half range / margin)."""
    l1, l2 = base["layers"]
    n, H = l1["sb"].shape
    k = base["k"]
    nc = l1["coef"].shape[2]
    theta0 = full_pack(base)
    s1, s2, s3 = l1["coef"].size, l2["coef"].size, l1["sb"].size
    cols, names = [], []

    def add(index0, vec, name):
        col = np.zeros(theta0.size)
        col[index0:index0 + vec.size] = vec
        cols.append(col)
        names.append(name)

    inner2 = l2["grid"][:, k:-k]
    reach = (0.5 * (inner2[:, -1] - inner2[:, 0]) / margin) if reach is None else np.asarray(reach, float)
    edges = [("l1", i, j, (i * H + j) * nc, l1["grid"][i], float(box[i]), float(box[i]))
             for i in range(n) for j in range(H)]
    edges += [("l2", j, 0, s1 + j * nc, l2["grid"][j], float(reach[j]), float(reach[j]) ** 2) for j in range(H)]
    for layer, a, b, index0, t, scale, amp in edges:
        P = _poly_columns(t, k, scale)
        for d in range(4):
            if layer == "l2" and d == 0:
                continue                      # a constant of a layer-2 edge cancels in W = KAN - KAN(0)
            add(index0, amp * P[d], f"{layer}[{a},{b}] y^{d}")
    for layer, a, b, index0, t, scale, amp in edges:
        P = _poly_columns(t, k, scale)
        Q, _ = np.linalg.qr(P.T, mode="complete")              # columns 4.. span the complement of the cubics
        for q in range(4, nc):
            add(index0, amp * residual * Q[:, q], f"{layer}[{a},{b}] r{q - 4}")
    for q in range(s3):
        add(s1 + s2 + q, np.ones(1), f"sb1[{q // H},{q % H}]")
    for q in range(l2["sb"].size):
        add(s1 + s2 + s3 + q, np.ones(1), f"sb2[{q}]")
    return theta0, np.stack(cols, axis=1), names


# ---------------------------------------------------------------------------------------------
# the fitness of a scaled KAN (exact scaling laws of the rule's inputs)
# ---------------------------------------------------------------------------------------------
def fitness_at_scale(rec, s):
    """The rule's fitness of sV from the record `rec` of V.  c_v*, boundary_min and w_scale scale by s; kappa*
    scales by s under the |x|^2 and x'Qx normalisations and is unchanged under W; the sublevel fraction and the
    grid's invalid term are unchanged.  A dead or failed record keeps its fitness."""
    from src.KAN import config, rule

    cv, kappa = rec.get("cv"), rec.get("kappa")
    if rec.get("dead") or rec.get("status") != "ok" or cv is None or not np.isfinite(cv):
        return float(rec["fitness"])
    cvs = float(cv) * s
    # kappa* scales with V under the |x|^2 and x'Qx normalisations; under W it is scale-free
    ks = None if kappa is None else float(kappa) * (1.0 if config.KAPPA_NORM == "w" else s)
    verified = bool(cvs > float(config.PD_EPS) and ks is not None and np.isfinite(ks) and ks > float(config.KAPPA_MIN))
    cost = rule.roa_rule(cvs, ks, rec["boundary_min"] * s, rec["w_scale"] * s, verified, volume=rec["volume"])
    return float(rec.get("invalid", 0.0) + cost)
