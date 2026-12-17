"""The KAN of src/KAN/kan_model.py in JAX (float64), for derivatives with respect to the KAN parameters.

build_terms returns the jitted function terms(params, statics, X) of the parameters (coef, sb, ss of both layers)
at given points X.  It returns W and grad W computed exactly as the numba evaluator does (src/KAN/evalkan.py:
increments and remainders per edge, spline pieces from the Taylor tables, silu by its series for
|d| <= SILU_SERIES_MAX), in vectorised form: the path of every edge is cut at the knots and each piece enters
through geometry weights (w0, w1, wr) contracted with the tables.  src/KAN/exact_train.py differentiates its
loss through terms.  Shapes and v_form are arguments; the module reads no configuration.
"""
from __future__ import annotations

import math

import numpy as np

from src.KAN import kan_model

_NS = kan_model.SILU_TERMS
_SMAX = kan_model.SILU_SERIES_MAX


def _jax():
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


# ---------------------------------------------------------------------------------------------
# the evaluation (pure jnp, mirrors src/KAN/evalkan.py)
# ---------------------------------------------------------------------------------------------
def build_terms(form, n_in, H, NI, tie_rule="split"):
    """The jitted function terms(params, statics, X) -> (W, grad W) for one KAN shape and v_form.

    tie_rule sets how the derivative with respect to the parameters is taken where a layer-2 path starts or ends
    exactly on a knot (for example when every hidden value at x = 0 is 0 and 0 is a knot).  "split":
    jnp.maximum / jnp.minimum, which split the derivative between the two sides of the tie; the values are
    correct, but the derivative with respect to a parameter that moves the hidden value at the origin is not.
    "path": the tie is resolved towards the path's own end, which gives the one-sided derivative, equal to the
    derivative because the spline is C^2 across the knot.  The values are identical under both rules."""
    jax = _jax()
    import jax.numpy as jnp

    eul = jnp.asarray(kan_model.eulerian(_NS + 1))
    fact = jnp.asarray([float(math.factorial(n)) for n in range(_NS + 1)])

    def sigmoid(y):
        e = jnp.exp(-jnp.abs(y))
        return jnp.where(y >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    def silu_d01(y):
        sg = sigmoid(y)
        tau = sigmoid(-y)
        return y * sg, sg * (1.0 + y * tau)

    def series_coeffs(y0):
        """c_n = s^(n)(y0)/n!, n = 0.._NS, for y0 of any shape -> (..., _NS + 1)."""
        sg = sigmoid(y0)[..., None]
        tau = sigmoid(-y0)[..., None]
        kk = jnp.arange(_NS + 2)
        spow = sg ** (kk + 1)                         # sigma^(k+1)
        tpow = tau ** kk                               # tau^k
        sig = [sg[..., 0]]
        for n in range(1, _NS + 1):
            ks = np.arange(n)
            terms = ((-1.0) ** ks) * eul[n, :n] * spow[..., :n] * tpow[..., n - ks]
            sig.append(jnp.sum(terms, axis=-1))
        s = [y0 * sig[0]] + [y0 * sig[n] + n * sig[n - 1] for n in range(1, _NS + 1)]
        return jnp.stack(s, axis=-1) / fact

    def silu_inc(c, s_y0, s1_y0, y0, d):
        """(increment, remainder, derivative increment) of silu from y0 by d (evalkan._silu_inc)."""
        small = jnp.abs(d) <= _SMAX
        ds = jnp.where(small, d, 0.0)
        acc = jnp.zeros_like(ds)
        acc1 = jnp.zeros_like(ds)
        for n in range(_NS, 1, -1):
            acc = acc * ds + c[..., n]
            acc1 = acc1 * ds + n * c[..., n]
        inc0_s = ds * (c[..., 1] + ds * acc)
        rem2_s = ds * ds * acc
        inc1_s = ds * acc1
        dd = jnp.where(small, 1.0, d)
        s, s1 = silu_d01(y0 + dd)
        inc0_d = s - s_y0
        rem2_d = inc0_d - s1_y0 * dd
        inc1_d = s1 - s1_y0
        return (jnp.where(small, inc0_s, inc0_d), jnp.where(small, rem2_s, rem2_d),
                jnp.where(small, inc1_s, inc1_d))

    def seg_weights(knots, y0, d):
        """Geometry weights of the path y0 -> y0 + d over every interval (evalkan._segments):
        knots (nodes, NK), y0 (nodes,) or (B, nodes), d (B, nodes) -> w0 (B, nodes, NI, 3) for (T1, T2, T3),
        w1 and wr (B, nodes, NI, 2) for (T2, T3)."""
        tl = knots[:, :-1]
        tr = knots[:, 1:]
        y0b = jnp.broadcast_to(y0, d.shape)[..., None]
        lo = tl[None] - y0b
        hi = tr[None] - y0b
        lo_path = jnp.minimum(d, 0.0)[..., None]
        hi_path = jnp.maximum(d, 0.0)[..., None]
        if tie_rule == "path":
            a = jnp.where(lo > lo_path, lo, lo_path)
            b = jnp.where(hi < hi_path, hi, hi_path)
        else:
            a = jnp.maximum(lo, lo_path)
            b = jnp.minimum(hi, hi_path)
        valid = (tr[None] > tl[None]) & (b > a)
        pos = (d >= 0.0)[..., None]
        p = jnp.where(pos, a, b)
        dl = jnp.where(valid, jnp.where(pos, b - a, a - b), 0.0)
        end = jnp.where(pos, b, a)
        u = jnp.where(valid, p - lo, 0.0)
        rest = jnp.where(valid, d[..., None] - end, 0.0)
        dl2 = dl * dl
        dl3 = dl2 * dl
        w0 = jnp.stack([dl, u * dl + dl2 / 2.0, u * u * dl / 2.0 + u * dl2 / 2.0 + dl3 / 6.0], axis=-1)
        w1 = jnp.stack([dl, u * dl + dl2 / 2.0], axis=-1)
        wr = jnp.stack([dl * rest + dl2 / 2.0, (u * dl + dl2 / 2.0) * rest + u * dl2 / 2.0 + dl3 / 6.0], axis=-1)
        return w0, w1, wr

    def locate(knots, y):
        """(I, inside, u) of y (B, nodes) in every node's knots (evalkan._locate)."""
        cnt = jnp.sum(knots[None, :, :] <= y[..., None], axis=-1)
        inside = (cnt >= 1) & (cnt <= NI)
        I = jnp.clip(cnt - 1, 0, NI - 1)
        tI = jnp.take_along_axis(jnp.broadcast_to(knots[None], y.shape + (NI + 1,)), I[..., None], axis=-1)[..., 0]
        return I, inside, jnp.where(inside, y - tI, 0.0)

    def rows(T, I):
        """T (nodes, out, NI, 4), I (B, nodes) -> (B, nodes, out, 4)."""
        Tp = jnp.transpose(T, (0, 2, 1, 3))            # (nodes, NI, out, 4)
        return Tp[jnp.arange(T.shape[0])[None, :], I]

    def terms(params, statics, X):
        """W (B,) and grad W (B, n) of the KAN at X (B, n)."""
        coef1, sb1, ss1, coef2, sb2, ss2 = params
        knots1, bd1, knots2, bd2 = statics
        T1 = jnp.einsum("ijm,iIrm->ijIr", coef1, bd1)             # (n, H, NI, 4)
        T2 = jnp.einsum("jom,jIrm->joIr", coef2, bd2)             # (H, 1, NI, 4)
        # the origin: phi1(0), h0, and layer 2's constants at h0
        zero = jnp.zeros((1, n_in))
        I0, in0, u0 = locate(knots1, zero)
        r0 = rows(T1, I0)[0]                                      # (n, H, 4)
        u0 = u0[0][:, None]
        S0 = jnp.where(in0[0][:, None], r0[..., 0] + u0 * (r0[..., 1] + u0 * (r0[..., 2] / 2.0 + u0 * r0[..., 3] / 6.0)), 0.0)
        phi1_0 = ss1 * S0                                         # silu(0) = 0
        h0 = jnp.sum(phi1_0, axis=0)                              # (H,)
        c_h0 = series_coeffs(h0)                                  # (H, NS + 1)
        s_h0, s1_h0 = silu_d01(h0)
        Ih, inh, uh = locate(knots2, h0[None, :])
        rh = rows(T2, Ih)[0, :, 0]                                # (H, 4)
        uh = uh[0]
        S2p_h0 = jnp.where(inh[0], rh[:, 1] + uh * (rh[:, 2] + uh * rh[:, 3] / 2.0), 0.0)
        phi2p_h0 = sb2[:, 0] * s1_h0 + ss2[:, 0] * S2p_h0         # (H,)
        c0 = series_coeffs(jnp.zeros(()))                          # (NS + 1,)
        # layer 1
        _, s1x = silu_d01(X)                                      # (B, n)
        si0, sr2, si1 = silu_inc(c0, 0.0, 0.5, 0.0, X)
        w0, w1, wr = seg_weights(knots1, jnp.zeros(n_in), X)      # (B, n, NI, .)
        acc0 = jnp.einsum("biIr,ijIr->bij", w0, T1[..., 1:4])
        acc1 = jnp.einsum("biIr,ijIr->bij", w1, T1[..., 2:4])
        accr = jnp.einsum("biIr,ijIr->bij", wr, T1[..., 2:4])
        Ix, inx, ux = locate(knots1, X)
        rx = rows(T1, Ix)                                         # (B, n, H, 4)
        ux = ux[..., None]
        S1x = jnp.where(inx[..., None], rx[..., 1] + ux * (rx[..., 2] + ux * rx[..., 3] / 2.0), 0.0)
        d1 = sb1[None] * s1x[..., None] + ss1[None] * S1x         # (B, n, H)
        dh = jnp.sum(sb1[None] * si0[..., None] + ss1[None] * acc0, axis=1)       # (B, H)
        Rj = jnp.sum(sb1[None] * sr2[..., None] + ss1[None] * accr, axis=1)
        dinc = sb1[None] * si1[..., None] + ss1[None] * acc1                       # (B, n, H)
        # layer 2
        y1 = h0[None, :] + dh
        _, s1y = silu_d01(y1)
        si0_2, sr2_2, si1_2 = silu_inc(c_h0[None], s_h0[None], s1_h0[None], h0[None], dh)
        T2s = T2[:, 0]                                            # (H, NI, 4)
        w0_2, w1_2, wr_2 = seg_weights(knots2, h0[None, :], dh)   # (B, H, NI, .)
        acc0_2 = jnp.einsum("bjIr,jIr->bj", w0_2, T2s[..., 1:4])
        acc1_2 = jnp.einsum("bjIr,jIr->bj", w1_2, T2s[..., 2:4])
        accr_2 = jnp.einsum("bjIr,jIr->bj", wr_2, T2s[..., 2:4])
        Iy, iny, uy = locate(knots2, y1)
        ry = rows(T2, Iy)[..., 0, :]                              # (B, H, 4)
        S1y = jnp.where(iny, ry[..., 1] + uy * (ry[..., 2] + uy * ry[..., 3] / 2.0), 0.0)
        p1 = sb2[None, :, 0] * s1y + ss2[None, :, 0] * S1y        # (B, H)
        if form == "plain":
            W = jnp.sum(sb2[None, :, 0] * si0_2 + ss2[None, :, 0] * acc0_2, axis=1)
            g = jnp.sum(p1[:, None, :] * d1, axis=2)
        else:
            W = jnp.sum((sb2[None, :, 0] * sr2_2 + ss2[None, :, 0] * accr_2) + phi2p_h0[None] * Rj, axis=1)
            dp = sb2[None, :, 0] * si1_2 + ss2[None, :, 0] * acc1_2
            g = jnp.sum(dp[:, None, :] * d1 + phi2p_h0[None, None, :] * dinc, axis=2)
        return W, g

    return jax.jit(terms)


BIG = 1.0e30     # sentinel coordinate outside every grid


def state_statics(state):
    """(knots1, Bd1, knots2, Bd2): the parameter-independent arrays of a state that terms takes as statics."""
    k = state["k"]
    l1, l2 = state["layers"]
    return (np.asarray(l1["grid"], float), kan_model.basis_tables(l1["grid"], k),
            np.asarray(l2["grid"], float), kan_model.basis_tables(l2["grid"], k))
