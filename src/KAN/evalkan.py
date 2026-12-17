"""Numba evaluators of a KAN candidate for the numerical check (src/KAN/deterministic_search.py) and the grid
stage (src/KAN/lattice.py).

The module has the interface of src/CPU/evalnb.py: the dynamics part (set_dynamics, _FIELDS and its offsets),
bnorm and the dynamics code of _abvr_point and point_full are the same; the V part (the GP bytecode
interpreters) is replaced by the KAN evaluator _kan_point.  The five entry points keep the names, arguments and
return values of src/CPU/evalnb.py, so the check calls them unchanged:

    _abvr_point(p, x)     -> W, a, b (m), x.grad W, grad W
    point_full(p, x)      -> W, a, b (m), grad a = H f + Jf' g, grad b (m x n) = H G_k + JG_k' g, grad W
    lattice_eval(p, X)    -> W, A, B, R on every row (parallel over the rows)
    lattice_vgrad(p, X)   -> "raw V", W, grad W; for the KAN raw V := W (W(0) = 0 exactly)
    _dual2(p, x)          -> W, grad W, Hessian

with a = grad W . f and b_k = grad W . G_k.  p = (opcodes, operands, literals, n_ops, parameters) is the packed
KAN of src/KAN/encode.py::program_arrays.

    W = sum_j dphi2_j                                   (kan.v_form plain:    KAN(x) - KAN(0))
    W = sum_j [R2 phi2_j + phi2_j'(h0_j) R_j]           (kan.v_form nolinear: KAN(x) - KAN(0) - grad KAN(0).x)
    dh_j = sum_i dphi1_ij,  R_j = sum_i R2 phi1_ij      (layer 1 from x = 0, layer 2 from h0_j = hidden value at 0)
    grad W_i = sum_j phi2_j'(h_j) phi1_ij'(x_i)         (plain)
    grad W_i = sum_j [dphi2'_j phi1_ij'(x_i) + phi2_j'(h0_j) dphi1'_ij]      (nolinear: grad V(x) - grad V(0))
    H_ik = sum_j [phi2_j''(h_j) phi1_ij'(x_i) phi1_kj'(x_k) + delta_ik phi2_j'(h_j) phi1_ij''(x_i)]

The increments dphi = phi(y0 + d) - phi(y0), the remainders R2 phi = phi(y0 + d) - phi(y0) - phi'(y0) d and
the derivative increments dphi' = phi'(y0 + d) - phi'(y0) of every edge are computed without forming a
difference of two values: the spline part piece by piece across the knots from the Taylor tables (_segments),
the silu part by its Taylor series in d for |d| <= SILU_SERIES_MAX and by direct differences above
(_silu_inc).  W and grad W therefore keep their relative accuracy as x -> 0.

n, m, H, G, k are compile-time constants of the process (the system module and config.KAN_*).
Config keys: system.name (SYMCLF_CPU_SYSTEM), verification.b_norm (SYMCLF_CPU_B_NORM), kan.width_hidden,
kan.grid, kan.k (SYMCLF_KAN_WIDTH_HIDDEN, SYMCLF_KAN_GRID, SYMCLF_KAN_K).
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from src.KAN import config
from src.KAN.kan_model import SILU_SERIES_MAX, SILU_TERMS

_sys = config.system()
_N = int(_sys.N_STATES)
_M = int(_sys.N_INPUTS)
_L1 = config.B_NORM == "l1"
_H = int(config.KAN_H)
_K = int(config.KAN_K)
_G = int(config.KAN_G)
_NI = _G + 2 * _K          # intervals of a node's extended grid
_NK = _NI + 1              # knots per node
_NS = int(SILU_TERMS)      # silu series terms n = 0.._NS
_SMAX = float(SILU_SERIES_MAX)

from numba import njit, prange  # noqa: E402  (after src/KAN/__init__ sets NUMBA_CACHE_DIR)

# offsets inside the flat array returned by _FIELDS
_OFF_G = _N                      # g[k, i] at _OFF_G + k * _N + i
_OFF_JF = _N + _M * _N           # Jf[i, j] at _OFF_JF + i * _N + j
_OFF_JG = _OFF_JF + _N * _N      # JG[k, i, j] at _OFF_JG + k * _N * _N + i * _N + j

_K_FIELDS = _N + _M * _N + _N * _N + _M * _N * _N
_FIELDS = None


def set_dynamics(fSR=None, GSR=None):
    """Compile fields(x, out) -> writes (f, G columns, Jf, JG) from the system's sympy dynamics."""
    global _FIELDS
    if _FIELDS is not None:
        return _FIELDS
    fSR = _sys.fSR if fSR is None else fSR
    GSR = _sys.GSR if GSR is None else GSR
    xs = sp.symbols(f"x1:{_N + 1}")
    drift = sp.Matrix(fSR(*xs))
    G = sp.Matrix(GSR(*xs))
    if G.shape != (_N, _M):
        raise ValueError(f"G must be {_N}x{_M}, got {G.shape}")
    jd = drift.jacobian(list(xs))
    parts = [sp.pycode(e) for e in list(drift)]
    for k in range(_M):
        parts += [sp.pycode(G[i, k]) for i in range(_N)]
    parts += [sp.pycode(jd[i, j]) for i in range(_N) for j in range(_N)]
    for k in range(_M):
        jc = sp.Matrix([G[i, k] for i in range(_N)]).jacobian(list(xs))
        parts += [sp.pycode(jc[i, j]) for i in range(_N) for j in range(_N)]
    if len(parts) != _K_FIELDS:
        raise RuntimeError(f"field count {len(parts)} != {_K_FIELDS}")
    unpack = "\n    ".join(f"x{i + 1} = x[{i}]" for i in range(_N))
    body = "\n    ".join(f"out[{i}] = float({p})" for i, p in enumerate(parts))
    src = f"def fields(x, out):\n    {unpack}\n    {body}\n    return out\n"
    ns = {"math": math}
    exec(src, ns)  # noqa: S102  (our own generated code)
    _FIELDS = njit(cache=False)(ns["fields"])
    return _FIELDS


set_dynamics()


# ---------------------------------------------------------------------------------------------
# the packed KAN (src/KAN/encode.py::program_arrays writes exactly this layout)
# ---------------------------------------------------------------------------------------------
_OFF_K1 = 0                              # literals: layer-1 knots, node i at _OFF_K1 + i * _NK
_OFF_K2 = _N * _NK                       # literals: layer-2 knots, node j at _OFF_K2 + j * _NK
LEN_LITERALS = _OFF_K2 + _H * _NK
_OFF_T1 = 0                              # parameters: T1[i, j, I, r] at _OFF_T1 + ((i * _H + j) * _NI + I) * 4 + r
_OFF_SB1 = _OFF_T1 + _N * _H * _NI * 4   # scale_base of layer 1, [i, j] at i * _H + j
_OFF_SS1 = _OFF_SB1 + _N * _H            # scale_sp of layer 1
_OFF_T2 = _OFF_SS1 + _N * _H             # T2[j, I, r] at _OFF_T2 + (j * _NI + I) * 4 + r
_OFF_SB2 = _OFF_T2 + _H * _NI * 4        # scale_base of layer 2, [j]
_OFF_SS2 = _OFF_SB2 + _H                 # scale_sp of layer 2
_OFF_C0 = _OFF_SS2 + _H                  # silu series coefficients s^(n)(0)/n!, n = 0.._NS
_OFF_CH0 = _OFF_C0 + _NS + 1             # ... at h0_j: _OFF_CH0 + j * (_NS + 1) + n
_OFF_H0 = _OFF_CH0 + _H * (_NS + 1)      # h0_j = hidden value j at x = 0
_OFF_P2H0 = _OFF_H0 + _H                 # phi2_j'(h0_j)
_OFF_SH0 = _OFF_P2H0 + _H                # silu(h0_j)
_OFF_S1H0 = _OFF_SH0 + _H                # silu'(h0_j)
LEN_PARAMETERS = _OFF_S1H0 + _H
FORM_PLAIN = 0
FORM_NOLINEAR = 1


@njit(cache=True, fastmath=False, nogil=True)
def _sigmoid(y):
    """1/(1 + e^-y) without overflow (as kan_model.sigmoid)."""
    e = math.exp(-abs(y))
    if y >= 0.0:
        return 1.0 / (1.0 + e)
    return e / (1.0 + e)


@njit(cache=True, fastmath=False, nogil=True)
def _silu3(y):
    """silu(y), silu'(y), silu''(y)."""
    sg = _sigmoid(y)
    tau = _sigmoid(-y)
    return y * sg, sg * (1.0 + y * tau), sg * tau * (2.0 + y * (tau - sg))


@njit(cache=True, fastmath=False, nogil=True)
def _silu_inc(parameters, c_off, s_y0, s1_y0, y0, d):
    """silu from y0 by d: (increment, second-order remainder, increment of the derivative).  |d| <= _SMAX:
    the Taylor series with c_n = s^(n)(y0)/n! at parameters[c_off + n]; above: direct differences."""
    if abs(d) <= _SMAX:
        acc = 0.0
        acc1 = 0.0
        for n in range(_NS, 1, -1):
            acc = acc * d + parameters[c_off + n]
            acc1 = acc1 * d + n * parameters[c_off + n]
        return d * (parameters[c_off + 1] + d * acc), d * d * acc, d * acc1
    s, s1, _ = _silu3(y0 + d)
    inc0 = s - s_y0
    return inc0, inc0 - s1_y0 * d, s1 - s1_y0


@njit(cache=True, fastmath=False, nogil=True)
def _segments(literals, k_off, parameters, t_off, t_stride, n_out, y0, d, acc0, acc1, accr):
    """Adds to acc0 / acc1 / accr[j] the spline increment S(y0+d) - S(y0), the derivative increment
    S'(y0+d) - S'(y0) and the remainder S(y0+d) - S(y0) - S'(y0) d of the n_out edges leaving one node (knots
    literals[k_off .. k_off + _NK); edge j's table T[I, r] at parameters[t_off + j * t_stride + I * 4 + r]).
    The path [y0, y0 + d] is cut at the knots, in offsets from y0 (so a path inside one interval has length d
    exactly); on each piece the interval's cubic is expanded at the piece's start (offset u into the interval):
        dS  = D1 dl + D2 dl^2/2 + D3 dl^3/6,  dS' = D2 dl + D3 dl^2/2,  D1 = T1 + T2 u + T3 u^2/2,  D2 = T2 + T3 u,
    and the remainder collects dS'(before the piece) * dl + D2 dl^2/2 + D3 dl^3/6, i.e. dS'(piece) * rest."""
    lo_path = d if d < 0.0 else 0.0
    hi_path = d if d > 0.0 else 0.0
    for I in range(_NI):
        tl = literals[k_off + I]
        tr = literals[k_off + I + 1]
        if not (tr > tl):
            continue
        lo = tl - y0
        hi = tr - y0
        a = lo if lo > lo_path else lo_path
        b = hi if hi < hi_path else hi_path
        if not (b > a):
            continue
        if d >= 0.0:
            p = a
            dl = b - a
            end = b
        else:
            p = b
            dl = a - b
            end = a
        u = p - lo
        rest = d - end
        dl2 = dl * dl
        dl3 = dl2 * dl
        w01 = dl
        w02 = u * dl + dl2 / 2.0
        w03 = u * u * dl / 2.0 + u * dl2 / 2.0 + dl3 / 6.0
        w12 = dl
        w13 = u * dl + dl2 / 2.0
        wr2 = dl * rest + dl2 / 2.0
        wr3 = (u * dl + dl2 / 2.0) * rest + u * dl2 / 2.0 + dl3 / 6.0
        for j in range(n_out):
            base = t_off + j * t_stride + I * 4
            t1 = parameters[base + 1]
            t2 = parameters[base + 2]
            t3 = parameters[base + 3]
            acc0[j] += t1 * w01 + t2 * w02 + t3 * w03
            acc1[j] += t2 * w12 + t3 * w13
            accr[j] += t2 * wr2 + t3 * wr3


@njit(cache=True, fastmath=False, nogil=True)
def _locate(literals, k_off, y):
    """The interval I with t_I <= y < t_I+1 of one node's knots, -1 outside [t_0, t_last)."""
    if not (y >= literals[k_off]) or not (y < literals[k_off + _NI]):
        return -1
    lo = 0
    hi = _NI
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if literals[k_off + mid] <= y:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True, fastmath=False, nogil=True)
def _kan_point(opcodes, literals, parameters, x, want_hess):
    """(W, grad W, Hessian) of the packed KAN at x; the Hessian only when want_hess (zeros otherwise)."""
    form = opcodes[0]
    dh = np.zeros(_H)
    R = np.zeros(_H)
    d1 = np.empty((_N, _H))
    d2 = np.empty((_N, _H))
    dinc = np.empty((_N, _H))
    acc0 = np.empty(_H)
    acc1 = np.empty(_H)
    accr = np.empty(_H)
    for i in range(_N):
        xi = x[i]
        _, s1x, s2x = _silu3(xi)
        si0, sr2, si1 = _silu_inc(parameters, _OFF_C0, 0.0, 0.5, 0.0, xi)
        for j in range(_H):
            acc0[j] = 0.0
            acc1[j] = 0.0
            accr[j] = 0.0
        k_off = _OFF_K1 + i * _NK
        t_off = _OFF_T1 + i * _H * _NI * 4
        _segments(literals, k_off, parameters, t_off, _NI * 4, _H, 0.0, xi, acc0, acc1, accr)
        I = _locate(literals, k_off, xi)
        u = xi - literals[k_off + I] if I >= 0 else 0.0
        for j in range(_H):
            if I >= 0:
                base = t_off + j * _NI * 4 + I * 4
                t1 = parameters[base + 1]
                t2 = parameters[base + 2]
                t3 = parameters[base + 3]
                S1 = t1 + u * (t2 + u * t3 / 2.0)
                S2 = t2 + u * t3
            else:
                S1 = 0.0
                S2 = 0.0
            sb = parameters[_OFF_SB1 + i * _H + j]
            ss = parameters[_OFF_SS1 + i * _H + j]
            d1[i, j] = sb * s1x + ss * S1
            d2[i, j] = sb * s2x + ss * S2
            dh[j] += sb * si0 + ss * acc0[j]
            R[j] += sb * sr2 + ss * accr[j]
            dinc[i, j] = sb * si1 + ss * acc1[j]
    W = 0.0
    g = np.zeros(_N)
    Hm = np.zeros((_N, _N))
    a0 = np.zeros(1)
    a1 = np.zeros(1)
    ar = np.zeros(1)
    for j in range(_H):
        y0 = parameters[_OFF_H0 + j]
        d = dh[j]
        y1 = y0 + d
        _, s1y, s2y = _silu3(y1)
        si0, sr2, si1 = _silu_inc(parameters, _OFF_CH0 + j * (_NS + 1), parameters[_OFF_SH0 + j],
                                  parameters[_OFF_S1H0 + j], y0, d)
        a0[0] = 0.0
        a1[0] = 0.0
        ar[0] = 0.0
        k_off = _OFF_K2 + j * _NK
        t_off = _OFF_T2 + j * _NI * 4
        _segments(literals, k_off, parameters, t_off, 0, 1, y0, d, a0, a1, ar)
        I = _locate(literals, k_off, y1)
        if I >= 0:
            u = y1 - literals[k_off + I]
            base = t_off + I * 4
            t1 = parameters[base + 1]
            t2 = parameters[base + 2]
            t3 = parameters[base + 3]
            S1 = t1 + u * (t2 + u * t3 / 2.0)
            S2 = t2 + u * t3
        else:
            S1 = 0.0
            S2 = 0.0
        sb = parameters[_OFF_SB2 + j]
        ss = parameters[_OFF_SS2 + j]
        p1 = sb * s1y + ss * S1
        p2 = sb * s2y + ss * S2
        p1h0 = parameters[_OFF_P2H0 + j]
        if form == FORM_PLAIN:
            W += sb * si0 + ss * a0[0]
            for i in range(_N):
                g[i] += p1 * d1[i, j]
        else:
            W += (sb * sr2 + ss * ar[0]) + p1h0 * R[j]
            dp = sb * si1 + ss * a1[0]
            for i in range(_N):
                g[i] += dp * d1[i, j] + p1h0 * dinc[i, j]
        if want_hess:
            for i in range(_N):
                for k in range(_N):
                    Hm[i, k] += p2 * d1[i, j] * d1[k, j]
                Hm[i, i] += p1 * d2[i, j]
    return W, g, Hm


@njit(cache=True, fastmath=False, nogil=True)
def _dual2(opcodes, operands, literals, n_ops, parameters, x):
    """W, grad W and the Hessian at x (interface of src/CPU/evalnb.py::_dual2, with W in place of raw V)."""
    return _kan_point(opcodes, literals, parameters, x, True)


@njit(cache=True, fastmath=False, nogil=True)
def bnorm(b):
    """rho-multiplier of the bounded-input optimum: sum |b_k| (l1) or ||b||_2 (l2)."""
    if _L1:
        s = 0.0
        for k in range(_M):
            s += abs(b[k])
        return s
    s = 0.0
    for k in range(_M):
        s += b[k] * b[k]
    return np.sqrt(s)


@njit(cache=False, fastmath=False, nogil=True)
def _abvr_point(opcodes, operands, literals, n_ops, parameters, x):
    """W, a, b (m-vector), x.grad W, grad W at one point (value + gradient only)."""
    v, g, _ = _kan_point(opcodes, literals, parameters, x, False)
    fld = _FIELDS(x, np.empty(_K_FIELDS))
    a = 0.0
    for i in range(_N):
        a += g[i] * fld[i]
    b = np.empty(_M)
    for k in range(_M):
        s = 0.0
        for i in range(_N):
            s += g[i] * fld[_OFF_G + k * _N + i]
        b[k] = s
    rad = 0.0
    for i in range(_N):
        rad += g[i] * x[i]
    return v, a, b, rad, g


@njit(cache=False, fastmath=False, nogil=True)
def point_full(opcodes, operands, literals, n_ops, parameters, x):
    """W, a, b (m), grad a (n), grad b (m x n), grad W (n): the callables of the SLSQP polish.
    ga = H f + Jf^T g ;  gb_k = H G[:,k] + JG_k^T g   (analytic derivatives, as in src/CPU/evalnb.py)."""
    v, g, h = _kan_point(opcodes, literals, parameters, x, True)
    fld = _FIELDS(x, np.empty(_K_FIELDS))
    drift = np.empty(_N)
    for i in range(_N):
        drift[i] = fld[i]
    ctrl = np.empty((_M, _N))
    for k in range(_M):
        for i in range(_N):
            ctrl[k, i] = fld[_OFF_G + k * _N + i]
    jd = np.empty((_N, _N))
    for i in range(_N):
        for j in range(_N):
            jd[i, j] = fld[_OFF_JF + i * _N + j]
    a = 0.0
    for i in range(_N):
        a += g[i] * drift[i]
    b = np.empty(_M)
    for k in range(_M):
        s = 0.0
        for i in range(_N):
            s += g[i] * ctrl[k, i]
        b[k] = s
    ga = h @ drift + jd.T @ g
    gb = np.empty((_M, _N))
    for k in range(_M):
        col = np.empty(_N)
        for i in range(_N):
            col[i] = ctrl[k, i]
        jc = np.empty((_N, _N))
        for i in range(_N):
            for j in range(_N):
                jc[i, j] = fld[_OFF_JG + k * _N * _N + i * _N + j]
        row = h @ col + jc.T @ g
        for j in range(_N):
            gb[k, j] = row[j]
    return v, a, b, ga, gb, g


@njit(cache=False, fastmath=False, parallel=True)
def lattice_eval(opcodes, operands, literals, n_ops, parameters, coords):
    """W, a, b (P x m), x.grad W on every row of coords, parallel over the rows."""
    P = coords.shape[0]
    V = np.empty(P)
    A = np.empty(P)
    B = np.empty((P, _M))
    R = np.empty(P)
    for i in prange(P):
        x = coords[i]
        v, a, b, rad, _ = _abvr_point(opcodes, operands, literals, n_ops, parameters, x)
        V[i] = v
        A[i] = a
        for k in range(_M):
            B[i, k] = b[k]
        R[i] = rad
    return V, A, B, R


@njit(cache=True, fastmath=False, parallel=True)
def lattice_vgrad(opcodes, operands, literals, n_ops, parameters, coords):
    """(raw V, W, grad W) on every row.  For the KAN "raw V" is W itself (W(0) = 0 exactly), so the grid
    stage's V - V(origin) equals W without cancellation."""
    P = coords.shape[0]
    Vv = np.empty(P)
    W = np.empty(P)
    Gr = np.empty((P, _N))
    for i in prange(P):
        v, g, _ = _kan_point(opcodes, literals, parameters, coords[i], False)
        Vv[i] = v
        W[i] = v
        for j in range(_N):
            Gr[i, j] = g[j]
    return Vv, W, Gr
