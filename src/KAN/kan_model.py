"""The KAN model (numpy, float64): pykan's layer form, the per-interval Taylor tables of the splines, the
constants at the origin, and save/load of a state.  The tables are evaluated both by the numba checker
(src/KAN/evalkan.py) and by the JAX implementation (src/KAN/jax_kan.py).

Architecture: pykan's KAN, width [n, H, 1].  Layer l maps inputs y_i to outputs

    out_j = sum_i phi_ij(y_i),   phi_ij(y) = sb_ij * silu(y) + ss_ij * S_ij(y),   S_ij(y) = sum_m c_ijm B_m(y; t_i)

with B-splines of degree k (k = 3, cubic) on G intervals of the node's grid t_i, extended by k knots on each
side (G + 2k + 1 knots, G + k coefficients); this is pykan's KANLayer with mask 1, identity node/subnode affine
maps and no symbolic branch.  The candidate is

    kan.v_form plain    : W(x) = KAN(x) - KAN(0)
    kan.v_form nolinear : W(x) = KAN(x) - KAN(0) - grad KAN(0) . x    (grad W(0) = 0 by construction)

A state is a dict {"layers": [{"grid", "coef", "sb", "ss"}, ...], "k", "G", "width", "v_form"}.

Evaluation (identical in numba and JAX): on interval I = [t_I, t_I+1) the cubic S is kept in Taylor form at t_I,
    S(y) = T0 + u (T1 + u (T2/2 + u T3/6)),  u = y - t_I,   T_r = S^(r)(t_I+) = sum_m c_m B_m^(r)(t_I+),
(0 outside [t_0, t_last); S is C^2 everywhere).  W is never formed as a difference of two KAN values: every
edge contributes its increment phi(y0 + d) - phi(y0) (plain) or its second-order remainder
phi(y0 + d) - phi(y0) - phi'(y0) d (nolinear), computed piece by piece across the knots from the Taylor
forms (spline) or from a series in d (silu, |d| <= SILU_SERIES_MAX).  W therefore keeps its relative accuracy
as x -> 0, as src/CPU/evalnb.py::_wdelta does for GP trees.

Config keys: kan.width_hidden, kan.grid, kan.k, kan.v_form.
"""
from __future__ import annotations

import math

import numpy as np

K_DEFAULT = 3
SILU_SERIES_MAX = 0.1     # |d| at or below: Taylor series of silu in d; above: direct differences
SILU_TERMS = 17           # series terms n = 0..SILU_TERMS (d^18/18! < 2e-34 at |d| = 0.1)
FORMS = ("plain", "nolinear")


# ---------------------------------------------------------------------------------------------
# pykan's spline utility (numpy port of kan/spline.py)
# ---------------------------------------------------------------------------------------------
def extend_grid(grid, k_extend=0):
    """pykan extend_grid: k knots added on each side with the grid's mean spacing."""
    grid = np.asarray(grid, dtype=float)
    h = (grid[:, [-1]] - grid[:, [0]]) / (grid.shape[1] - 1)
    for _ in range(k_extend):
        grid = np.concatenate([grid[:, [0]] - h, grid], axis=1)
        grid = np.concatenate([grid, grid[:, [-1]] + h], axis=1)
    return grid


# ---------------------------------------------------------------------------------------------
# Taylor tables: B_m^(r)(t_I+) for every interval I, then T[i, j, I, r] = sum_m c_ijm B_m^(r)(t_I+)
# ---------------------------------------------------------------------------------------------
def _basis_derivs_at(t, k, y, interval):
    """(k + 1, NK - 1 - k): B_m^(r)(y) for r = 0..k, y in [t_I, t_I+1) (right limit), de Boor's
    value and derivative recursions with 0/0 -> 0 (pykan's nan_to_num)."""
    nk = len(t)
    vals = [np.zeros(nk - 1)]
    vals[0][interval] = 1.0
    for p in range(1, k + 1):
        prev = vals[-1]
        cur = np.zeros(nk - 1 - p)
        for m in range(nk - 1 - p):
            d1 = t[m + p] - t[m]
            d2 = t[m + p + 1] - t[m + 1]
            a = (y - t[m]) / d1 * prev[m] if d1 != 0.0 else 0.0
            b = (t[m + p + 1] - y) / d2 * prev[m + 1] if d2 != 0.0 else 0.0
            cur[m] = a + b
        vals.append(cur)
    der = {0: vals}
    for r in range(1, k + 1):
        dr = [np.zeros(nk - 1 - p) for p in range(k + 1)]
        for p in range(r, k + 1):
            prev = der[r - 1][p - 1]
            for m in range(nk - 1 - p):
                d1 = t[m + p] - t[m]
                d2 = t[m + p + 1] - t[m + 1]
                a = prev[m] / d1 if d1 != 0.0 else 0.0
                b = prev[m + 1] / d2 if d2 != 0.0 else 0.0
                dr[p][m] = p * (a - b)
        der[r] = dr
    return np.stack([der[r][k] for r in range(k + 1)])


def basis_tables(grid, k=K_DEFAULT):
    """Bd (in, NI, k + 1, n_coef) with Bd[i, I, r, m] = B_m^(r)(t_I+) on node i's grid; 0 for an empty
    interval (t_I == t_I+1)."""
    grid = np.asarray(grid, dtype=float)
    n_in, nk = grid.shape
    ni = nk - 1
    out = np.zeros((n_in, ni, k + 1, nk - 1 - k))
    for i in range(n_in):
        t = grid[i]
        for interval in range(ni):
            if t[interval + 1] > t[interval]:
                out[i, interval] = _basis_derivs_at(t, k, t[interval], interval)
    return out


def tables(coef, bd):
    """T (in, out, NI, 4): the Taylor coefficients (S, S', S'', S''') at the left knot of every interval."""
    return np.einsum("ijm,iIrm->ijIr", np.asarray(coef, float), np.asarray(bd, float))


def spline_eval(T, grid, y):
    """S, S', S'' at y (batch, in) -> each (batch, in, out), from the Taylor tables."""
    y = np.asarray(y, dtype=float)
    n, n_in = y.shape
    n_out = T.shape[1]
    ni = grid.shape[1] - 1
    S = np.zeros((n, n_in, n_out))
    dS = np.zeros_like(S)
    d2S = np.zeros_like(S)
    for i in range(n_in):
        t = grid[i]
        idx = np.searchsorted(t, y[:, i], side="right") - 1
        inside = (idx >= 0) & (idx < ni)
        idc = np.clip(idx, 0, ni - 1)
        u = np.where(inside, y[:, i] - t[idc], 0.0)[:, None]
        tt = T[i][:, idc, :].transpose(1, 0, 2)          # (batch, out, 4)
        t0, t1, t2, t3 = tt[..., 0], tt[..., 1], tt[..., 2], tt[..., 3]
        m = inside[:, None]
        S[:, i, :] = np.where(m, t0 + u * (t1 + u * (t2 / 2.0 + u * t3 / 6.0)), 0.0)
        dS[:, i, :] = np.where(m, t1 + u * (t2 + u * t3 / 2.0), 0.0)
        d2S[:, i, :] = np.where(m, t2 + u * t3, 0.0)
    return S, dS, d2S


# ---------------------------------------------------------------------------------------------
# silu and its derivatives (Eulerian form: sigma^(n) = sum_k (-1)^k E(n,k) sigma^(k+1) tau^(n-k), tau = 1 - sigma)
# ---------------------------------------------------------------------------------------------
def eulerian(nmax):
    """E[n, k], n = 0..nmax (Eulerian numbers of the first kind)."""
    E = np.zeros((nmax + 1, nmax + 1))
    E[0, 0] = 1.0
    for n in range(1, nmax + 1):
        for k in range(n):
            E[n, k] = (k + 1) * E[n - 1, k] + ((n - k) * E[n - 1, k - 1] if k >= 1 else 0.0)
    return E


_EUL = eulerian(SILU_TERMS + 1)


def sigmoid(y):
    y = np.asarray(y, dtype=float)
    e = np.exp(-np.abs(y))
    return np.where(y >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def silu_derivs(y0, nmax=SILU_TERMS):
    """s^(n)(y0), n = 0..nmax, for a scalar y0 (s = silu)."""
    sg = float(sigmoid(y0))
    tau = float(sigmoid(-y0))
    sig = np.empty(nmax + 1)            # sigma^(n)(y0)
    sig[0] = sg
    for n in range(1, nmax + 1):
        acc = 0.0
        for k in range(n):
            acc += (-1.0) ** k * _EUL[n, k] * sg ** (k + 1) * tau ** (n - k)
        sig[n] = acc
    s = np.empty(nmax + 1)
    s[0] = y0 * sg
    for n in range(1, nmax + 1):
        s[n] = y0 * sig[n] + n * sig[n - 1]
    return s


def silu(y):
    y = np.asarray(y, dtype=float)
    return y * sigmoid(y)


def silu_d1(y):
    y = np.asarray(y, dtype=float)
    return sigmoid(y) * (1.0 + y * sigmoid(-y))


def series_coeffs(y0):
    """c_n = s^(n)(y0) / n!, n = 0..SILU_TERMS."""
    d = silu_derivs(y0)
    return np.array([d[n] / math.factorial(n) for n in range(len(d))])


# ---------------------------------------------------------------------------------------------
# layer evaluation and the direct KAN value
# ---------------------------------------------------------------------------------------------


def layer_tables(layer, k):
    bd = basis_tables(layer["grid"], k)
    return bd, tables(layer["coef"], bd)


def layer_forward(layer, y, k, T=None):
    """out (batch, out) and the spline part S (batch, in, out) of one layer at inputs y (batch, in)."""
    if T is None:
        T = layer_tables(layer, k)[1]
    S, _, _ = spline_eval(T, layer["grid"], y)
    base = silu(y)
    phi = layer["sb"][None, :, :] * base[:, :, None] + layer["ss"][None, :, :] * S
    return np.sum(phi, axis=1), S


def kan_value(state, x):
    """KAN(x) (batch,), evaluated directly (reference only; the checker's W is built from increments)."""
    y = np.asarray(x, dtype=float)
    for layer in state["layers"]:
        y, _ = layer_forward(layer, y, state["k"])
    return y[:, 0]


# ---------------------------------------------------------------------------------------------
# the numbers both evaluators need at the base points (x = 0 for layer 1, h0 for layer 2)
# ---------------------------------------------------------------------------------------------
def derived(state):
    """Tables and the constants at the origin: T1, T2, h0 (hidden values at x = 0), phi2'(h0), and the
    silu series coefficients at 0 and at every h0_j."""
    k = state["k"]
    l1, l2 = state["layers"]
    _, T1 = layer_tables(l1, k)
    _, T2 = layer_tables(l2, k)
    n_in, H = l1["sb"].shape
    zero = np.zeros((1, n_in))
    S0, dS0, _ = spline_eval(T1, l1["grid"], zero)
    phi1_0 = l1["sb"] * silu(0.0) + l1["ss"] * S0[0]                  # (n_in, H)
    h0 = np.zeros(H)
    for i in range(n_in):                                            # sum in input order
        h0 = h0 + phi1_0[i]
    S2, dS2, _ = spline_eval(T2, l2["grid"], h0[None, :])
    phi2p_h0 = l2["sb"][:, 0] * silu_d1(h0) + l2["ss"][:, 0] * dS2[0, :, 0]
    c0 = series_coeffs(0.0)
    ch0 = np.stack([series_coeffs(float(v)) for v in h0])
    return {"T1": T1, "T2": T2, "h0": h0, "phi2p_h0": phi2p_h0, "c0": c0, "ch0": ch0,
            "silu_h0": silu(h0), "silu_d1_h0": silu_d1(h0)}


def save_state(path, state, **extra):
    """Writes the state (and any extra arrays) to an .npz file, layer l's arrays under keys l{l}_<name>."""
    arrays = {"k": state["k"], "G": state["G"], "width": np.asarray(state["width"]),
              "v_form": np.asarray(state["v_form"])}
    for l, layer in enumerate(state["layers"]):
        for key, value in layer.items():
            arrays[f"l{l}_{key}"] = value
    arrays.update(extra)
    np.savez(path, **arrays)


def load_state(path):
    """Reads a state written by save_state."""
    z = np.load(path, allow_pickle=False)
    width = [int(v) for v in z["width"]]
    layers = [{key: np.asarray(z[f"l{l}_{key}"], float) for key in ("grid", "coef", "sb", "ss")}
              for l in range(len(width) - 1)]
    return {"layers": layers, "k": int(z["k"]), "G": int(z["G"]), "width": width, "v_form": str(z["v_form"])}
