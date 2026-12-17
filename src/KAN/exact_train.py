"""Train a KAN control Lyapunov function V on the numerical check's own CLF conditions.

    python -m src.KAN.exact_train examples/cartpole4d_kan        (from the repository root)

System x' = f(x) + G(x) u, |u_k| <= rho, with a = grad V . f and b_k = grad V . G_k.  The loss is the fitness of
src/KAN/rule.py evaluated at the numbers of the unchanged numerical check (src/KAN/deterministic_search.py):

    1a  W >= c |x|^2                         c_v* = min over the box of min(W/|x|^2, x.grad V/(2|x|^2))   c_v* > 1e-4
    1b  x.grad V >= 2 c |x|^2                (the second part of the min)
    2   a - rho sum_k |b_k| + gamma1 <= -kappa W
                                             kappa* = -max over {W > 0} of (a - rho sum_k |b_k| + gamma1)/W   kappa* > 0
    2a  the same where some b_k = 0          (accepted when rho |b_k| <= B_REL_TOL |a|)
    2b  the same at the origin               (projected points along the linearisation's worst directions)
    Verdict, gate, rho, gamma1, box, grid, seeds and tolerances are the check's, read from the same config.

One optimisation step:
    1. Run the check on the current KAN (CPU processes) -> c_v*, kappa* and every endpoint of its searches.
    2. Loss = the rule on (c_v*, kappa*, boundary_min, w_scale, volume) [+ cost term, below].
    3. Gradient with respect to the KAN parameters (JAX), exact at the check's worst points (envelope theorem):
         1a / 1b / 2 with b != 0   derivative of the row's expression at the minimising / maximising point;
         2a (worst point has b_k ~ 0) a multiplier u_k replaces -rho sign(b_k): the derivative of
                                   (a - rho sum|b0| + sum_k u_k (b_k - b0_k) + gamma1)/W, where u = -mu W and mu is the
                                   least-squares solution of grad(a/W) = mu . grad b on the free coordinates (not on
                                   a face of the box), clipped to |u_k| <= rho;
         2b (worst point is an origin point) as 2 / 2a at that point.
    4. L-BFGS proposes a direction; a weak Wolfe line search on the true loss prices each trial with a full check.
       Screening: a lower bound of the loss (exact rows 1a, 1b, 2 on the base grid and on every endpoint collected
       so far) shortens a trial without a check when it already exceeds the sufficient-decrease bound.
    5. If the line search fails, a proximal bundle step: every KAN priced near the current one contributes its loss
       and slope; the step minimises the bundle model, failed trials join the bundle, and the run stops
       ("no_descent") when the model predicts no further decrease.

    The residual of each worst point (distance from stationarity of its row) is reported every step.
    Volume: the loss uses the exact sublevel count; its derivative is that of a soft count (kan.exact.vol_tau).
    Cost term (kan.exact.hjb_weight > 0): H = mean over the base grid of |r_s| / |x|^2 (|.| smoothed by HJB_EPS),
    r_s = s a + x'Qx - s^2 b'R^-1 b / 4 the HJB residual of sV, at the scale s* minimising H (Q, R of the system).
    For a verified KAN the loss gains weight x clip(1 - target / H, 0, 1); its derivative runs through a and b at s*
    (envelope theorem).
    Scale move (kan.exact.scale_move): V -> sV multiplies c_v* by s and leaves kappa* and the volume unchanged, so the
    loss of sV for a verified KAN is predicted from its numbers; the move is tried when it is predicted to reach the
    rule's floor (loss 0) or when no other descent is left, and kept only if the check on sV confirms the decrease.

Start: x'x (kan.exact.start null) or a saved KAN (.npz).  Coordinates: src/KAN/parameters.py::build_map, with the
slopes of the quadratic form in units 1 and all others in units kan.exact.scale_other.  The layer-2 grids are fixed.

Records in <runs>/<job>/: <job>_steps.jsonl, <job>_numerically_verified.csv, <job>_champion.npz, states/step_<k>.npz,
<job>_summary.json, config.yaml, effective_env.txt, code_version.txt.
Stop: loss 0 (the rule's floor), kan.exact.max_steps, kan.max_hours, or no descent left.

Config keys: kan.exact.* (SYMCLF_KAN_X_*), kan.cma.residual, kan.cma.dormant_reach, kan.slsqp_workers,
kan.max_hours, grid.points_per_axis, fitness.*, verification.*.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BIG = 1.0e300
HJB_EPS = 1.0e-3          # smoothing of |r|/|x|^2 in the cost number


def _setup(example_dir):
    example_dir = os.path.abspath(example_dir)
    for path in (example_dir, ROOT):
        if path not in sys.path:
            sys.path.insert(0, path)
    from src.KAN import settings

    config_path = os.environ.get("SYMCLF_KAN_CONFIG") or os.path.join(example_dir, "config.yaml")
    applied = settings.apply(config_path, quiet=True)
    import src.KAN

    src.KAN.apply_numba_cache_dir()
    return example_dir, config_path, applied


def _unique_rows(points, lo, hi):
    """Endpoints as the check treats them: finite, clipped to the box, origin excluded; duplicates dropped."""
    out, seen = [], set()
    for z in np.asarray(points, float).reshape(-1, lo.size):
        if not np.all(np.isfinite(z)):
            continue
        z = np.clip(z, lo, hi)
        if float(z @ z) <= 0.0:
            continue
        key = z.tobytes()
        if key not in seen:
            seen.add(key)
            out.append(z)
    return np.asarray(out, float).reshape(-1, lo.size)


def min_norm(A, B, c, iters=2000):
    """min || A'lam + B'mu + c ||, lam and mu on their simplices (Frank-Wolfe, exact line search)."""
    ka, kb = A.shape[0], B.shape[0]
    lam = np.full(ka, 1.0 / ka) if ka else np.zeros(0)
    mu = np.full(kb, 1.0 / kb) if kb else np.zeros(0)
    r = c.copy()
    if ka:
        r = r + A.T @ lam
    if kb:
        r = r + B.T @ mu
    for _ in range(int(iters)):
        dr = np.zeros_like(r)
        da = db = None
        if ka:
            ia = int(np.argmin(A @ r))
            da = -lam.copy()
            da[ia] += 1.0
            dr = dr + A.T @ da
        if kb:
            ib = int(np.argmin(B @ r))
            db = -mu.copy()
            db[ib] += 1.0
            dr = dr + B.T @ db
        den = float(dr @ dr)
        if not den > 0.0:
            break
        step = float(np.clip(-(r @ dr) / den, 0.0, 1.0))
        if step <= 1e-14:
            break
        if ka:
            lam = lam + step * da
        if kb:
            mu = mu + step * db
        r = r + step * dr
    return lam, mu, r


def _simplex(v):
    """Euclidean projection onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    k = np.arange(1, v.size + 1)
    cond = u - css / k > 0
    rho_ = k[cond][-1]
    return np.maximum(v - css[rho_ - 1] / rho_, 0.0)


def bundle_qp(G, e, t, iters=3000):
    """min over the simplex of  t/2 |G'lam|^2 + e.lam  (accelerated projected gradient); returns lam, p = G'lam."""
    m = G.shape[0]
    lam = np.zeros(m)
    lam[int(np.argmin(e))] = 1.0
    if m == 1:
        return lam, G[0].copy()
    K = G @ G.T
    L = max(t * float(np.linalg.norm(K, 2)), 1e-300)
    y, tk = lam.copy(), 1.0
    for _ in range(int(iters)):
        grad = t * (K @ y) + e
        new = _simplex(y - grad / L)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        y = new + ((tk - 1.0) / tn) * (new - lam)
        if np.max(np.abs(new - lam)) < 1e-14:
            lam = new
            break
        lam, tk = new, tn
    return lam, G.T @ lam


class Exact:
    """Exact loss, its derivative at the check's worst points, and the screening lower bound for one KAN family."""

    CAP_W, CAP_R, CAP_K, CAP_ACT = 1024, 256, 2048, 32
    ACC_PD, ACC_K = 32768, 65536

    def __init__(self, example_dir, start_file=None, log=print, pool=True):
        self.example_dir, self.config_path, self.applied = _setup(example_dir)
        from src.KAN import config, evalkan, kan_model, lattice, parameters, rule
        from src.KAN import deterministic_search as ds
        from src.KAN.util import _worker_init, _worker_warm
        from src.KAN.encode import program_arrays
        from src.KAN.jax_kan import _jax, build_terms, state_statics

        self.parameters, self.config, self.evalkan, self.kan_model = parameters, config, evalkan, kan_model
        self.lattice, self.rule, self.ds, self.program_arrays = lattice, rule, ds, program_arrays
        self.log = log
        env = os.environ
        self.scale_other = float(env.get("SYMCLF_KAN_X_SCALE_OTHER", "0.03"))
        self.grid2 = float(env.get("SYMCLF_KAN_X_GRID2", "1.0"))
        self.margin = float(env.get("SYMCLF_KAN_X_MARGIN", "5.0"))
        self.residual = float(env.get("SYMCLF_KAN_CMA_RESIDUAL", "0.1"))
        self.dormant_reach = float(env.get("SYMCLF_KAN_CMA_DORMANT_REACH", "0.1"))
        self.vol_tau = float(env.get("SYMCLF_KAN_X_VOL_TAU", "0.05"))
        self.eps_active = float(env.get("SYMCLF_KAN_X_EPS", "0.05"))
        # cost term: HJB residual of the best multiple sV, a hinge in the verified branch of the fitness; weight 0 = off
        self.hjb_weight = float(env.get("SYMCLF_KAN_X_HJB_WEIGHT", "0"))
        self.hjb_target = float(env.get("SYMCLF_KAN_X_HJB_TARGET", "0.2"))
        start_file = start_file if start_file is not None else (env.get("SYMCLF_KAN_X_START", "") or "")
        self.start_file = start_file

        sysmod = config.system()
        n, m_in = int(sysmod.N_STATES), int(sysmod.N_INPUTS)
        # m inputs with the rate a - rho sum_k |b_k| (b_norm l1).  A component with b_k = 0 at a worst point gets its
        # own multiplier u_k (|u_k| <= rho); the others enter as -rho sign(b_k).
        if m_in < 1 or config.B_NORM != "l1":
            raise ValueError("src/KAN/exact_train.py: at least one input and b_norm l1 (the GP's a - rho sum |b_k|)")
        self.n, self.m = n, m_in
        box = np.asarray(config.box(), float)
        self.box = box
        bounds = config.bounds()
        self.lo, self.hi = np.ascontiguousarray(bounds[:, 0]), np.ascontiguousarray(bounds[:, 1])
        H, form = int(config.KAN_H), config.KAN_V_FORM
        self.H = H
        if start_file:
            base = kan_model.load_state(start_file)
            if base["v_form"] != form:
                raise ValueError(f"kan.exact.start {start_file}: v_form {base['v_form']} != {form}")
        else:             # exactly x1^2 + ... + xn^2
            base = parameters.quadratic_L_kan(np.eye(n), H, config.KAN_G, box, config.KAN_K, form, self.margin,
                                           self.dormant_reach, grid2_halfrange=self.grid2)
        reach = np.asarray([box[j] if j < n else self.dormant_reach for j in range(H)], float)
        self.base = base
        theta0, T, names = parameters.build_map(base, box, self.margin, self.residual, reach=reach)
        self.theta0, self.T, self.names = theta0, T, names
        self.dim = T.shape[1]
        quad = np.asarray([nm.startswith("l1[") and nm.endswith("y^1") and int(nm.split(",")[1].split("]")[0]) < n
                           for nm in names])
        self.S = np.where(quad, 1.0, self.scale_other)          # natural size of every coordinate (w = z / S)
        z_start = np.zeros(self.dim)
        if not start_file:   # hidden units unused by x'x: small linear edges (V stays x'x)
            rs = np.random.default_rng(int(config.KAN_SEED))
            for q, nm in enumerate(names):
                if nm.startswith("l1[") and nm.endswith("y^1") and int(nm.split(",")[1].split("]")[0]) >= n:
                    z_start[q] = 0.1 * rs.choice([-1.0, 1.0])
        self.z_start = z_start

        # --- process pool for the check's SLSQP searches (results identical to the serial check) ---
        self.pool, self.workers = None, 0
        workers = int(config.KAN_SLSQP_WORKERS)
        if pool and workers > 0:
            import multiprocessing as mp

            t0 = time.time()
            self.pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init,
                                                     initargs=(self.example_dir,))
            pids = self.pool.map(_worker_warm, [program_arrays(base, None, n)] * workers)
            ds.set_process_pool(self.pool, workers)
            self.workers = workers
            log(f"SLSQP pool: {workers} processes ({len(set(pids))} distinct) warm in {time.time() - t0:.1f} s")

        # --- base grid (the check's grid stage) ---
        ctx = lattice.grid_context(config.grid_points(), tuple(config.box()))
        self.ctx = ctx
        n_grid = ctx["points"].shape[0]
        g_idx = np.stack(np.unravel_index(np.arange(n_grid), ctx["shape"]), axis=1)
        on_face = np.any((g_idx == 0) | (g_idx == np.asarray(ctx["shape"])[None, :] - 1), axis=1)

        # --- JAX ---
        jax = _jax()
        jnp = jax.numpy
        self.jax, self.jnp = jax, jnp
        NI = int(config.KAN_G) + 2 * int(config.KAN_K)
        terms = build_terms(form, n, H, NI, tie_rule="path")
        statics = tuple(jnp.asarray(np.asarray(a, float)) for a in state_statics(base))
        l1, l2 = base["layers"]
        s1, s2, s3 = l1["coef"].size, l2["coef"].size, l1["sb"].size
        sh1, sh2, shb1, shb2 = l1["coef"].shape, l2["coef"].shape, l1["sb"].shape, l2["sb"].shape
        th0, Tm = jnp.asarray(theta0), jnp.asarray(T)
        ss1, ss2 = jnp.asarray(np.asarray(l1["ss"], float)), jnp.asarray(np.asarray(l2["ss"], float))
        rho, gamma1 = float(config.RHO), float(config.GAMMA1)
        pd_eps, pd_tol, k_min = float(config.PD_EPS), float(config.PD_RATE_TOL), float(config.KAPPA_MIN)
        gate, k_scale = float(config.GATE_KAPPA_CAP), float(config.KAPPA_SCALE)
        roa_w, roa_c, roa_m = float(config.ROA_WEIGHT), float(config.ROA_C_TARGET), float(config.ROA_RHO_MULTIPLIER)
        pens = ((float(config.PEN_CV), float(config.PEN_CV_TARGET)), (float(config.PEN_KAPPA),
                float(config.PEN_KAPPA_TARGET)), (float(config.PEN_VOL), float(config.PEN_VOL_TARGET)))
        vol_tau = self.vol_tau
        Xg = jnp.asarray(ctx["points"])
        Fg = jnp.asarray(ctx["f_values"])
        Gg = jnp.asarray(np.ascontiguousarray(ctx["g_values"]))          # (m, P, n)
        face = jnp.asarray(on_face)
        # cost-term constants: Q, R of the system, x'Qx on the grid, the log grid of scales s
        Qm = np.asarray(sysmod.Q_MATRIX, float).reshape(n, n)
        self.r_inv = np.linalg.inv(np.asarray(sysmod.R_MATRIX, float).reshape(m_in, m_in))
        self.q_grid = np.einsum("pi,ij,pj->p", ctx["points"], Qm, ctx["points"])
        self.s_grid = np.exp(np.linspace(np.log(0.01), np.log(100.0), 64))
        qg, r_inv, s_grid = jnp.asarray(self.q_grid), jnp.asarray(self.r_inv), jnp.asarray(self.s_grid)
        hjb_w, hjb_t = self.hjb_weight, self.hjb_target
        GOLD = (np.sqrt(5.0) - 1.0) / 2.0

        def unpack(z):
            theta = th0 + Tm @ z
            return (theta[:s1].reshape(sh1), theta[s1 + s2:s1 + s2 + s3].reshape(shb1), ss1,
                    theta[s1:s1 + s2].reshape(sh2), theta[s1 + s2 + s3:].reshape(shb2), ss2)

        def wg(z, X):
            return terms(unpack(z), statics, X)

        def q_w(z, X):                       # row 1a
            W, _ = wg(z, X)
            return W / jnp.sum(X * X, axis=1)

        def q_r(z, X):                       # row 1b
            _, g = wg(z, X)
            return jnp.sum(X * g, axis=1) / (2.0 * jnp.sum(X * X, axis=1))

        def phi(z, X, F, G, U, B0, M):       # rows 2, 2a (M = 1: multiplier form at a point with some b_k = 0)
            W, g = wg(z, X)
            a = jnp.sum(g * F, axis=1) + gamma1
            b = jnp.einsum("pi,pki->pk", g, G.reshape((G.shape[0], m_in, n)))      # (P, m): G is stored (P, m n)
            pos = W > 0.0
            Ws = jnp.where(pos, W, 1.0)
            plain = (a - rho * jnp.sum(jnp.abs(b), axis=1)) / Ws
            mult = (a - rho * jnp.sum(jnp.abs(B0), axis=1) + jnp.sum(U * (b - B0), axis=1)) / Ws
            return jnp.where(pos, jnp.where(M > 0, mult, plain), -BIG)

        origin_row = jnp.asarray(ctx["radius_squared"] <= 0.0)

        def grid_numbers(z):
            W, g = wg(z, Xg)
            W = jnp.where(origin_row, 0.0, W)            # W(0) = 0 for every KAN: a constant, no derivative
            bmin = jnp.min(jnp.where(face, W, BIG))
            # median of |W|: value from a sort without derivative, derivative from the grid point(s) holding it
            # (avoids differentiating through jnp.sort / jnp.median)
            absw = jnp.abs(W)
            srt = jnp.sort(jax.lax.stop_gradient(absw))
            m_lo, m_hi = srt[(n_grid - 1) // 2], srt[n_grid // 2]
            held = (absw == m_lo) | (absw == m_hi)
            carried = jnp.sum(jnp.where(held, absw, 0.0)) / jnp.sum(held)
            wscale = jnp.maximum(jax.lax.stop_gradient(0.5 * (m_lo + m_hi) - carried) + carried, 1.0e-300)
            c_max = roa_m * bmin
            posc = c_max > 0.0
            hard = jnp.where(posc, jnp.mean((W < c_max).astype(W.dtype)), 0.0)
            tau = jax.lax.stop_gradient(vol_tau * jnp.abs(c_max)) + 1.0e-300
            soft = jnp.where(posc, jnp.mean(jax.nn.sigmoid((c_max - W) / tau)), 0.0)
            vol = jax.lax.stop_gradient(hard - soft) + soft          # exact count's value, soft count's derivative
            r2 = jnp.sum(Xg * Xg, axis=1)
            ok = r2 > 0.0
            r2s = jnp.where(ok, r2, 1.0)
            qmin = jnp.min(jnp.where(ok, jnp.minimum(W / r2s, jnp.sum(Xg * g, axis=1) / (2.0 * r2s)), BIG))
            a = jnp.sum(g * Fg, axis=1) + gamma1
            b = jnp.einsum("pi,kpi->pk", g, Gg)                                    # (P, m)
            pos = ok & (W > 0.0)
            rmax = jnp.max(jnp.where(pos, (a - rho * jnp.sum(jnp.abs(b), axis=1)) / jnp.where(pos, W, 1.0), -BIG))
            H, s_star = hjb_of(W, a - gamma1, b, c_max, r2)
            return bmin, wscale, vol, hard, soft, qmin, rmax, H, s_star

        def hjb_of(W, a, b, c_max, r2):
            """(H, s*): H = mean over the base grid (origin excluded) of |r_s(x)| / |x|^2, |.| smoothed by HJB_EPS,
            with r_s = s a + x'Qx - s^2 b'R^-1 b / 4 the HJB residual of sV, at the scale s* minimising H.  s* comes
            from a 64-point log grid and 60 golden-section steps without derivative; the derivative of H then runs
            through a and b at s* (envelope theorem).  Same arithmetic as Exact.hjb_host."""
            ok = r2 > 0.0
            wgt = ok.astype(W.dtype)             # every base-grid point except the origin
            cnt = jnp.maximum(jnp.sum(wgt), 1.0e-300)
            r2s = jnp.where(ok, r2, 1.0)
            beta = jnp.einsum("pk,kl,pl->p", b, r_inv, b)
            a0, beta0 = jax.lax.stop_gradient(a), jax.lax.stop_gradient(beta)

            def f_of(sc, aa, bb):
                # mean of |r|/|x|^2 with |.| smoothed as sqrt(r^2 + eps^2) - eps: smooth in s, so s* is a stationary
                # point and the envelope theorem applies (with a plain |r| the minimiser can sit on a kink)
                rr = (sc * aa + qg - 0.25 * sc * sc * bb) / r2s
                return jnp.sum(wgt * (jnp.sqrt(rr * rr + HJB_EPS * HJB_EPS) - HJB_EPS)) / cnt
            fs = jax.vmap(lambda sc: f_of(sc, a0, beta0))(s_grid)
            i = jnp.argmin(fs)
            lo = jnp.log(s_grid[jnp.maximum(i - 1, 0)])
            hi = jnp.log(s_grid[jnp.minimum(i + 1, s_grid.shape[0] - 1)])

            def body(_, st):
                lo_, hi_, x1, x2, f1, f2 = st
                shrink = f1 < f2
                hi_n = jnp.where(shrink, x2, hi_)
                lo_n = jnp.where(shrink, lo_, x1)
                x1_n = jnp.where(shrink, hi_n - GOLD * (hi_n - lo_n), x2)
                x2_n = jnp.where(shrink, x1, lo_n + GOLD * (hi_n - lo_n))
                f1_n = jnp.where(shrink, f_of(jnp.exp(x1_n), a0, beta0), f2)
                f2_n = jnp.where(shrink, f1, f_of(jnp.exp(x2_n), a0, beta0))
                return lo_n, hi_n, x1_n, x2_n, f1_n, f2_n
            x1 = hi - GOLD * (hi - lo)
            x2 = lo + GOLD * (hi - lo)
            st = jax.lax.fori_loop(0, 60, body, (lo, hi, x1, x2, f_of(jnp.exp(x1), a0, beta0), f_of(jnp.exp(x2), a0, beta0)))
            s_star = jax.lax.stop_gradient(jnp.exp(0.5 * (st[0] + st[1])))
            return f_of(s_star, a, beta), s_star

        def rule_j(cv, kappa, bmin, wscale, vol):
            """src/KAN/rule.py (roa_rule, check_gate, numerically_verified) in jnp -> (fitness, verified)."""
            pd_valid = cv > pd_eps + pd_tol
            kap = jnp.where((gate > 0.0) & (~pd_valid), -gate, kappa)
            verified = (cv > pd_eps) & (kap > k_min)

            def hinge(w, t, v):
                return w * jnp.clip((t - v) / t, 0.0, 1.0)
            pen = hinge(*pens[0], cv) + hinge(*pens[1], kap) + hinge(*pens[2], vol)
            f_ver = roa_w * jnp.clip(1.0 - bmin / (wscale * roa_c), 0.0, 1.0) + pen
            f_un = (roa_w * (1.0 + jnp.log1p(jnp.maximum(-kap, 0.0) / k_scale))
                    + 2.0 * roa_w * jnp.clip(1.0 - cv / pd_eps, 0.0, BIG) + pen)
            return jnp.where(verified, f_ver, f_un), verified

        def cost_term(H, verified):
            """Cost hinge of the verified branch: weight x clip(1 - target / H, 0, 1), 0 when H <= target."""
            if hjb_w <= 0.0:
                return jnp.asarray(0.0)
            return jnp.where(verified, hjb_w * jnp.clip(1.0 - hjb_t / jnp.maximum(H, 1e-300), 0.0, 1.0), 0.0)

        def numbers_b(z, Xw, mw, Xr, mr, Xk, Fk, Gk, U, B0, Mk, mk):
            cvw = jnp.min(jnp.where(mw > 0, q_w(z, Xw), BIG))
            cvr = jnp.min(jnp.where(mr > 0, q_r(z, Xr), BIG))
            m1 = jnp.max(jnp.where(mk > 0, phi(z, Xk, Fk, Gk, U, B0, Mk), -BIG))
            return jnp.minimum(cvw, cvr), -m1

        def loss_b(z, *args):
            cv, kappa = numbers_b(z, *args)
            bmin, wscale, vol, hard, soft, _, _, H, s_star = grid_numbers(z)
            f_rule, verified = rule_j(cv, kappa, bmin, wscale, vol)
            term = cost_term(H, verified)
            return f_rule + term, (cv, kappa, bmin, wscale, hard, soft, H, s_star, f_rule, term)

        def lower_bound(z, Aw, maw, Ar, mar, Ak, AF, AG, mak):
            """Lower bound of the rule's part of the loss (the cost term is >= 0, so also of the whole loss)."""
            bmin, wscale, vol, hard, soft, qmin, rmax, _, _ = grid_numbers(z)
            cv = jnp.minimum(qmin, jnp.minimum(jnp.min(jnp.where(maw > 0, q_w(z, Aw), BIG)),
                                               jnp.min(jnp.where(mar > 0, q_r(z, Ar), BIG))))
            zero, zero2 = jnp.zeros(Ak.shape[0]), jnp.zeros((Ak.shape[0], m_in))
            m = jnp.maximum(rmax, jnp.max(jnp.where(mak > 0, phi(z, Ak, AF, AG, zero2, zero2, zero), -BIG)))
            return rule_j(cv, -m, bmin, wscale, hard)[0], (cv, -m)

        def pieces(z, Xw, Xr, Xk, Fk, Gk, U, B0, Mk):
            return q_w(z, Xw), q_r(z, Xr), phi(z, Xk, Fk, Gk, U, B0, Mk)

        def smooth(z):
            bmin, wscale, vol, _, _, _, _, _, _ = grid_numbers(z)
            return jnp.stack([bmin, wscale, vol])

        self._loss_b = jax.jit(jax.value_and_grad(loss_b, has_aux=True))
        self._hjb_grad = jax.jit(jax.grad(lambda z, *a: loss_b(z, *a)[1][6]))     # dH/dz, for tests
        self._loss_jvp = jax.jit(lambda z, t, *a: jax.jvp(lambda q: loss_b(q, *a)[0], (z,), (t,))[1])
        self._numbers_jvp = jax.jit(lambda z, t, *a: jax.jvp(lambda q: jnp.stack(numbers_b(q, *a)), (z,), (t,))[1])
        self._numbers_jac = jax.jit(jax.jacrev(lambda z, *a: jnp.stack(numbers_b(z, *a))))
        self._numbers = jax.jit(numbers_b)
        self._lower = jax.jit(lower_bound)
        self._pieces = jax.jit(pieces)
        self._pieces_jac = jax.jit(jax.jacrev(pieces))
        self._smooth_jac = jax.jit(jax.jacrev(smooth))
        self._rule_grad = jax.jit(jax.grad(lambda *a_: rule_j(*a_)[0], argnums=(0, 1, 2, 3, 4)))
        self._hidden = None
        # endpoints collected so far; rows 1a, 1b, 2 evaluated there give the screening lower bound
        self.acc = {"w": np.zeros((0, n)), "r": np.zeros((0, n)), "k": np.zeros((0, n))}
        self._acc_dev = None
        self.n_checks = 0
        self.check_seconds = 0.0

    # ------------------------------------------------------------------------------------------------
    def close(self):
        if self.pool is not None:
            self.ds.set_process_pool(None, 0)
            self.pool.close()
            self.pool.join()
            self.pool = None

    def state_of(self, z):
        return self.parameters.full_unpack(self.base, self.theta0 + self.T @ np.asarray(z, float))

    def fields(self, X):
        n, ev = self.n, self.evalkan
        F = np.empty((X.shape[0], n))
        G = np.empty((X.shape[0], self.m * n))             # row q: G[:, 0], G[:, 1], ... at point q (m blocks of n)
        for q, x in enumerate(X):
            fld = ev._FIELDS(np.ascontiguousarray(x, float), np.empty(ev._K_FIELDS))
            F[q] = fld[:n]
            G[q] = fld[ev._OFF_G:ev._OFF_G + self.m * n]
        return F, G

    # --- step 1: the check and the rule ---------------------------------------------------------------
    def exact(self, z):
        t0 = time.perf_counter()
        state = self.state_of(z)
        prog = self.program_arrays(state, None, self.n)
        collect = []
        try:
            numbers = self.ds.deterministic_search(state, None, collect=collect)
        except Exception as exc:  # noqa: BLE001
            numbers = {"status": "failed", "error": repr(exc)}
        grid = self.lattice.lattice_numbers(state, None)
        fit = self.rule.fitness_fixed_constants(state, None, check_fn=lambda *_: dict(numbers), grid=grid, extra=0.0)
        seconds = time.perf_counter() - t0
        self.n_checks += 1
        self.check_seconds += seconds
        gated = fit.get("check") or {}
        ex = {"z": np.asarray(z, float).copy(), "state": state, "prog": prog, "numbers": numbers, "gated": gated,
              "grid": grid, "F": float(fit["fitness"]), "verified": bool(fit["numerically_verified"]),
              "dead": bool(fit["dead"]), "cv": numbers.get("cv"), "kappa": gated.get("kappa"),
              "kappa_check": numbers.get("kappa"), "volume": float(grid["sublevel_fraction"]),
              "boundary_min": float(grid["boundary_min"]), "w_scale": float(grid["w_scale"]),
              "collect": collect, "seconds": seconds}
        ex["nonquad_max"], ex["nonquad_mean"] = (None, None) if ex["dead"] else self.nonquadratic(prog)
        ex["F_rule"] = ex["F"]
        ex["hjb"], ex["hjb_scale"], ex["hjb_points"] = ((None, None, 0) if (ex["dead"] or self.hjb_weight <= 0.0)
                                                        else self.hjb_host(prog))   # computed only when the term is on
        ex["hjb_term"] = 0.0 if ex["hjb"] is None else self.cost_term_host(ex["hjb"], ex["verified"])
        # loss = rule + cost term (verified branch only)
        ex["F"] = ex["F_rule"] + ex["hjb_term"]
        self._sets(ex)
        self._accumulate(ex)
        return ex

    def _sets(self, ex):
        """Collect the points each number of the check was taken over, grouped by stage as in the check."""
        src = {}
        for name, arr in ex["collect"]:
            src.setdefault(name, []).append(np.asarray(arr, float).reshape(-1, self.n))
        num = ex["numbers"]

        def rows(names, extra):
            parts = [a for nm in names for a in src.get(nm, [])]
            if num.get(extra) is not None:
                parts.append(np.asarray(num[extra], float).reshape(1, self.n))
            return _unique_rows(np.concatenate(parts) if parts else np.zeros((0, self.n)), self.lo, self.hi)
        ex["Xw"] = rows(("pd_slsqp", "pd_nm"), "pd_point")
        ex["Xr"] = rows(("radial_nm",), "pd_radial_point")
        rate_on = bool(num.get("rate_on")) and num.get("status") == "ok"
        ex["Xk"] = rows(("ascent_accepted", "origin_ray", "rate_slsqp", "rate_nm"), "worst_point") if rate_on \
            else np.zeros((0, self.n))
        origin = _unique_rows(np.concatenate(src["origin_ray"]), self.lo, self.hi) if (rate_on and "origin_ray" in src) \
            else np.zeros((0, self.n))
        keys = {row.tobytes() for row in origin}
        ex["is_origin"] = np.asarray([row.tobytes() in keys for row in ex["Xk"]], bool)

    def _accumulate(self, ex):
        changed = False
        rmin = 1.0e-9 * float(np.linalg.norm(self.box))     # drop points too close to the origin
        for key, cap, name in (("w", self.ACC_PD, "Xw"), ("r", self.ACC_PD, "Xr"), ("k", self.ACC_K, "Xk")):
            new = ex[name]
            if new.shape[0]:
                new = new[np.linalg.norm(new, axis=1) > rmin]
            if new.shape[0]:
                have = {row.tobytes() for row in self.acc[key]}
                add = np.asarray([row for row in new if row.tobytes() not in have], float).reshape(-1, self.n)
                if add.shape[0]:
                    self.acc[key] = np.concatenate([self.acc[key], add])[-cap:]
                    changed = True
        if changed:
            self._acc_dev = None

    # --- step 3: the check's points, their multipliers and residuals -----------------------------------
    def bundle(self, ex):
        """Values, multipliers u and stationarity residuals at the check's points (rows 1a, 1b, 2, 2a, 2b)."""
        cfg, n = self.config, self.n
        rho, gamma1 = float(cfg.RHO), float(cfg.GAMMA1)
        prog = ex["prog"]
        from src.KAN.evalkan import _dual2, point_full

        span = 0.5 * (self.hi - self.lo)
        tol = 1.0e-9 * span

        def free_of(x):
            return (x > self.lo + tol) & (x < self.hi - tol)

        def rel(gradient, x, value):
            """Stationarity residual of a point: the largest change of the value along one free coordinate over the
            length min(box half width, |x|), relative to the value (|x| because near the origin the ratios vary on
            the scale of the radius)."""
            fr = free_of(x)
            if not np.any(fr):
                return 0.0
            length = np.minimum(span, float(np.linalg.norm(x)))
            return float(np.max(np.abs(np.asarray(gradient, float)[fr]) * length[fr]) / max(abs(value), 1e-300))

        Xw, Xr, Xk = ex["Xw"], ex["Xr"], ex["Xk"]
        qw = np.empty(Xw.shape[0])
        res_w = np.empty(Xw.shape[0])
        for q, x in enumerate(Xw):
            c = point_full(*prog, np.ascontiguousarray(x))
            r2 = float(x @ x)
            qw[q] = float(c[0]) / r2
            res_w[q] = rel(np.asarray(c[5], float) / r2 - 2.0 * float(c[0]) * x / (r2 * r2), x, qw[q])
        qr = np.empty(Xr.shape[0])
        res_r = np.empty(Xr.shape[0])
        for q, x in enumerate(Xr):
            v, g, h = _dual2(*prog, np.ascontiguousarray(x))
            g, h = np.asarray(g, float), np.asarray(h, float)
            r2 = float(x @ x)
            qr[q] = float(x @ g) / (2.0 * r2)
            res_r[q] = rel((g + h @ x) / (2.0 * r2) - float(x @ g) * x / (r2 * r2), x, qr[q])
        mk = np.full(Xk.shape[0], -np.inf)
        m_in = self.m
        U = np.zeros((Xk.shape[0], m_in))
        B0 = np.zeros((Xk.shape[0], m_in))
        Mk = np.zeros(Xk.shape[0])
        res_k = np.zeros(Xk.shape[0])
        clipped = np.zeros(Xk.shape[0], bool)
        for q, x in enumerate(Xk):
            c = point_full(*prog, np.ascontiguousarray(x))
            W, a = float(c[0]), float(c[1]) + gamma1
            b = np.asarray(c[2], float).reshape(m_in)
            if not (np.isfinite(W) and W > 0.0 and np.isfinite(a) and np.all(np.isfinite(b))):
                continue
            ga, gb, gW = np.asarray(c[3], float), np.asarray(c[4], float).reshape(m_in, n), np.asarray(c[5], float)
            nb = float(np.sum(np.abs(b)))
            mk[q] = (a - rho * nb) / W
            B0[q] = b
            fr = free_of(x)
            # components with b_k = 0 (the check's acceptance rule, per component) get a multiplier u_k; the others
            # enter with u_k = -rho sign(b_k), for which the multiplier form equals the plain one
            zero_k = rho * np.abs(b) <= float(cfg.B_REL_TOL) * abs(a)
            sgn = np.where(zero_k, 0.0, np.sign(b))
            off = float(np.sum(np.abs(b[~zero_k])))
            gh = (ga - rho * (sgn @ gb)) / W - (a - rho * off) * gW / (W * W)
            U[q] = -rho * sgn
            full = gh
            if np.any(zero_k):
                Gz = gb[zero_k][:, fr]                              # (number of zero components, free coordinates)
                mu = np.linalg.lstsq(Gz.T, gh[fr], rcond=None)[0] if (np.any(fr) and Gz.size) else np.zeros(int(zero_k.sum()))
                u = -mu * W
                if np.any(np.abs(u) > rho):
                    clipped[q] = True
                    u = np.clip(u, -rho, rho)
                U[q, zero_k], Mk[q] = u, 1.0
                full = gh - mu @ gb[zero_k]
            res_k[q] = rel(full, x, mk[q])
        b_ = {"Xw": Xw, "qw": qw, "res_w": res_w, "Xr": Xr, "qr": qr, "res_r": res_r, "Xk": Xk, "mk": mk, "U": U,
              "B0": B0, "Mk": Mk, "res_k": res_k, "clipped": clipped, "is_origin": ex["is_origin"].copy()}
        Fk, Gk = self.fields(Xk) if Xk.shape[0] else (np.zeros((0, n)), np.zeros((0, self.m * n)))
        b_["Fk"], b_["Gk"] = Fk, Gk
        # the check's numbers recomputed from these points (must equal the check's own)
        b_["cv_host"] = float(min(np.min(qw) if qw.size else np.inf, np.min(qr) if qr.size else np.inf))
        b_["kmax_host"] = float(np.max(mk)) if mk.size else -np.inf
        jw, jr = (int(np.argmin(qw)) if qw.size else -1), (int(np.argmin(qr)) if qr.size else -1)
        jk = int(np.argmax(mk)) if (mk.size and np.any(np.isfinite(mk))) else -1
        b_["worst"] = {
            "pd_stage": "1a" if (qw.size and (not qr.size or qw[jw] <= qr[jr])) else "1b",
            "pd_residual": float(res_w[jw] if (qw.size and (not qr.size or qw[jw] <= qr[jr])) else (res_r[jr] if qr.size else 0.0)),
            "pd_r": float(np.linalg.norm(Xw[jw] if (qw.size and (not qr.size or qw[jw] <= qr[jr])) else Xr[jr])) if (qw.size or qr.size) else None,
            "rate_kind": None if jk < 0 else ("2b" if b_["is_origin"][jk] else ("2a" if Mk[jk] > 0 else "2")),
            "rate_residual": None if jk < 0 else float(res_k[jk]),
            "rate_u": None if jk < 0 else (float(U[jk, 0]) if m_in == 1 else U[jk].tolist()),
            "rate_b": None if jk < 0 else float(np.sum(np.abs(B0[jk]))),
            "rate_u_clipped": None if jk < 0 else bool(clipped[jk]),
            "rate_r": None if jk < 0 else float(np.linalg.norm(Xk[jk])),
            "rate_point": None if jk < 0 else Xk[jk].tolist(),
        }
        return b_

    # --- fixed-size padded arrays for the jitted functions ------------------------------------------------
    def _pad(self, X, cap, fill=None):
        X = np.asarray(X, float)
        k = X.shape[0]
        if k > cap:
            raise ValueError(f"{k} rows > capacity {cap}")
        if X.ndim == 1:
            out = np.zeros(cap)
            out[:k] = X
            return out
        out = np.tile(0.5 * self.box if fill is None else fill, (cap, 1)).astype(float)
        out[:k] = X
        return out

    def _args(self, b_):
        jnp = self.jnp
        kw, kr, kk = b_["Xw"].shape[0], b_["Xr"].shape[0], b_["Xk"].shape[0]
        keep_k = np.arange(kk)
        if kk > self.CAP_K:
            keep_k = np.argsort(-b_["mk"])[:self.CAP_K]
        keep_w = np.arange(kw) if kw <= self.CAP_W else np.argsort(b_["qw"])[:self.CAP_W]
        keep_r = np.arange(kr) if kr <= self.CAP_R else np.argsort(b_["qr"])[:self.CAP_R]
        mask = lambda k, cap: self._pad(np.ones(k), cap)     # noqa: E731
        live = (b_["Mk"][keep_k] >= 0).astype(float)         # rows with Mk < 0 are masked out
        zero_f, zero_g, zero_m = np.zeros(self.n), np.zeros(self.m * self.n), np.zeros(self.m)
        return tuple(jnp.asarray(a) for a in (
            self._pad(b_["Xw"][keep_w], self.CAP_W), mask(keep_w.size, self.CAP_W),
            self._pad(b_["Xr"][keep_r], self.CAP_R), mask(keep_r.size, self.CAP_R),
            self._pad(b_["Xk"][keep_k], self.CAP_K), self._pad(b_["Fk"][keep_k], self.CAP_K, zero_f),
            self._pad(b_["Gk"][keep_k], self.CAP_K, zero_g), self._pad(b_["U"][keep_k], self.CAP_K, zero_m),
            self._pad(b_["B0"][keep_k], self.CAP_K, zero_m), self._pad(np.maximum(b_["Mk"][keep_k], 0.0), self.CAP_K),
            self._pad(live, self.CAP_K)))

    def value_grad(self, z, b_):
        """(loss, d loss / dz, (c_v, kappa, boundary_min, w_scale, volume, soft volume, H, s*, rule, term)) at the
        check's points."""
        (value, aux), grad = self._loss_b(self.jnp.asarray(np.asarray(z, float)), *self._args(b_))
        return float(value), np.asarray(grad, float), tuple(float(a) for a in aux)

    def selftest(self, z, b_, seed=0, tol=1.0e-6):
        """Compare forward- and reverse-mode derivatives of the loss and of (c_v, kappa) along random directions.
        A mismatch above tol indicates a faulty JAX/XLA setup (some XLA flags give wrong reverse-mode derivatives);
        the run does not start on it.  tol leaves room for rounding."""
        jnp = self.jnp
        zj, args = jnp.asarray(np.asarray(z, float)), self._args(b_)
        (_, _), grad = self._loss_b(zj, *args)
        J = np.asarray(self._numbers_jac(zj, *args), float)
        grad = np.asarray(grad, float)
        rng = np.random.default_rng(seed)
        worst = 0.0
        for _ in range(3):
            t = rng.normal(size=self.dim) * self.S
            f_loss = float(self._loss_jvp(zj, jnp.asarray(t), *args))
            f_num = np.asarray(self._numbers_jvp(zj, jnp.asarray(t), *args), float)
            for fwd, rev in ((f_loss, float(grad @ t)), (f_num[0], float(J[0] @ t)), (f_num[1], float(J[1] @ t))):
                worst = max(worst, abs(fwd - rev) / max(abs(fwd), abs(rev), 1e-300) if max(abs(fwd), abs(rev)) > 1e-12
                            else 0.0)
        return worst, worst <= tol


    def lower(self, z):
        """Lower bound of the loss at z: the rule on the exact values of rows 1a, 1b, 2 at the base-grid points and
        at every endpoint collected so far, with the exact grid numbers."""
        jnp = self.jnp
        if self._acc_dev is None:
            out = []
            for key, cap in (("w", self.ACC_PD), ("r", self.ACC_PD), ("k", self.ACC_K)):
                X = self.acc[key]
                out += [jnp.asarray(self._pad(X, cap)), jnp.asarray(self._pad(np.ones(X.shape[0]), cap))]
            Fk, Gk = self.fields(self.acc["k"]) if self.acc["k"].shape[0] else (np.zeros((0, self.n)),
                                                                                   np.zeros((0, self.m * self.n)))
            zero_f, zero_g = np.zeros(self.n), np.zeros(self.m * self.n)
            self._acc_dev = (out[0], out[1], out[2], out[3], out[4], jnp.asarray(self._pad(Fk, self.ACC_K, zero_f)),
                             jnp.asarray(self._pad(Gk, self.ACC_K, zero_g)), out[5])
        value, (cv, kappa) = self._lower(jnp.asarray(np.asarray(z, float)), *self._acc_dev)
        return float(value), float(cv), float(kappa)

    def aggregated(self, z, b_, aux, eps):
        """Shortest convex combination (in the natural units S) of the derivatives of all pieces within eps of the
        worst ones -> (direction in w, its norm, number of pieces used); a stationarity measure."""
        jnp, K = self.jnp, self.CAP_ACT
        cv, kappa, bmin, wscale, vol = aux[:5]
        qw, qr, mk = b_["qw"], b_["qr"], b_["mk"].copy()
        mk[b_["Mk"] < 0] = -np.inf
        qmin = min(np.min(qw) if qw.size else np.inf, np.min(qr) if qr.size else np.inf)
        tol_q = eps * max(abs(qmin), float(self.config.PEN_CV_TARGET))
        iw = np.flatnonzero(qw <= qmin + tol_q)
        iw = iw[np.argsort(qw[iw])][:K]
        ir = np.flatnonzero(qr <= qmin + tol_q)
        ir = ir[np.argsort(qr[ir])][:K]
        top = float(np.max(mk)) if mk.size else -np.inf
        ik = np.flatnonzero(mk >= top - eps * max(1.0, abs(top))) if np.isfinite(top) else np.zeros(0, int)
        ik = ik[np.argsort(-mk[ik])][:K]
        zero_f, zero_g, zero_m = np.zeros(self.n), np.zeros(self.m * self.n), np.zeros(self.m)
        zj = jnp.asarray(np.asarray(z, float))
        Jw, Jr, Jk = self._pieces_jac(
            zj, jnp.asarray(self._pad(b_["Xw"][iw], K)), jnp.asarray(self._pad(b_["Xr"][ir], K)),
            jnp.asarray(self._pad(b_["Xk"][ik], K)), jnp.asarray(self._pad(b_["Fk"][ik], K, zero_f)),
            jnp.asarray(self._pad(b_["Gk"][ik], K, zero_g)), jnp.asarray(self._pad(b_["U"][ik], K, zero_m)),
            jnp.asarray(self._pad(b_["B0"][ik], K, zero_m)), jnp.asarray(self._pad(np.maximum(b_["Mk"][ik], 0.0), K)))
        Jq = np.concatenate([np.asarray(Jw, float)[:iw.size], np.asarray(Jr, float)[:ir.size]])
        Jm = np.asarray(Jk, float)[:ik.size]
        dcv, dk, db, dws, dv = (float(v) for v in self._rule_grad(*(jnp.asarray(float(v)) for v in
                                                                      (cv, kappa, bmin, wscale, vol))))
        Js = np.asarray(self._smooth_jac(zj), float)
        c = (db * Js[0] + dws * Js[1] + dv * Js[2]) * self.S
        A = (-dk) * Jm * self.S[None, :] if (dk != 0.0 and Jm.shape[0]) else np.zeros((0, self.dim))
        B = dcv * Jq * self.S[None, :] if (dcv != 0.0 and Jq.shape[0]) else np.zeros((0, self.dim))
        _, _, r = min_norm(A, B, c)
        return -r, float(np.linalg.norm(r)), int(A.shape[0] + B.shape[0])

    def scaled_z(self, z, scale):
        """Coordinates z of scale x V: the layer-2 spline coefficients and base weights times s, mapped back to z by
        least squares.
        V -> sV multiplies c_v*, boundary_min and w_scale by s and leaves kappa* and the volume unchanged; the
        constant of a layer-2 edge, which no coordinate carries, cancels in W."""
        base = self.base
        l1, l2 = base["layers"]
        s1, s2, s3 = l1["coef"].size, l2["coef"].size, l1["sb"].size
        theta = self.theta0 + self.T @ np.asarray(z, float)
        target = theta.copy()
        target[s1:s1 + s2] *= scale
        target[s1 + s2 + s3:] *= scale
        return np.linalg.lstsq(self.T, target - self.theta0, rcond=None)[0]

    def hjb_host(self, prog):
        """Cost number (H, s*, points used) of one KAN on the host (numpy, numba evaluator); arithmetic of hjb_of."""
        from src.KAN.evalkan import lattice_vgrad

        ctx = self.ctx
        Xg = ctx["points"]
        _, W, Gr = lattice_vgrad(*prog, np.ascontiguousarray(Xg))
        W = np.where(ctx["radius_squared"] <= 0.0, 0.0, W)
        a = np.sum(Gr * ctx["f_values"], axis=1)
        b = np.stack([np.sum(Gr * ctx["g_values"][k], axis=1) for k in range(self.m)], axis=1)      # (P, m)
        r2 = ctx["radius_squared"]
        ok = r2 > 0.0
        wgt = ok.astype(float)
        cnt = max(float(np.sum(wgt)), 1.0e-300)
        r2s = np.where(ok, r2, 1.0)
        beta = np.einsum("pk,kl,pl->p", b, self.r_inv, b)
        q = self.q_grid
        gold = (np.sqrt(5.0) - 1.0) / 2.0

        def f_of(sc):
            rr = (sc * a + q - 0.25 * sc * sc * beta) / r2s
            return float(np.sum(wgt * (np.sqrt(rr * rr + HJB_EPS * HJB_EPS) - HJB_EPS)) / cnt)
        fs = np.asarray([f_of(sc) for sc in self.s_grid])
        i = int(np.argmin(fs))
        lo = np.log(self.s_grid[max(i - 1, 0)])
        hi = np.log(self.s_grid[min(i + 1, self.s_grid.size - 1)])
        x1 = hi - gold * (hi - lo)
        x2 = lo + gold * (hi - lo)
        f1, f2 = f_of(np.exp(x1)), f_of(np.exp(x2))
        for _ in range(60):
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - gold * (hi - lo)
                f1 = f_of(np.exp(x1))
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + gold * (hi - lo)
                f2 = f_of(np.exp(x2))
        s_star = float(np.exp(0.5 * (lo + hi)))
        return f_of(s_star), s_star, int(np.sum(ok))

    def cost_term_host(self, H, verified):
        if self.hjb_weight <= 0.0 or not verified:
            return 0.0
        return float(self.hjb_weight * np.clip(1.0 - self.hjb_target / max(H, 1e-300), 0.0, 1.0))

    def nonquadratic(self, prog):
        """Distance of the KAN from its own quadratic part x'Px, P = Hess W(0)/2: (max, mean) of |W - x'Px| / x'Px
        on the base grid."""
        from src.KAN.evalkan import _dual2, lattice_vgrad

        H = np.asarray(_dual2(*prog, np.zeros(self.n))[2], float)
        P = 0.25 * (H + H.T)
        Xg = self.ctx["points"]
        _, W, _ = lattice_vgrad(*prog, np.ascontiguousarray(Xg))
        quad = np.einsum("pi,ij,pj->p", Xg, P, Xg)
        ok = (self.ctx["radius_squared"] > 0.0) & (quad > 0.0)
        if not np.any(ok):
            return None, None
        rel = np.abs(W[ok] - quad[ok]) / quad[ok]
        return float(np.max(rel)), float(np.mean(rel))

    def hidden_over_grid(self, state):
        hid, _ = self.kan_model.layer_forward(state["layers"][0], self.ctx["points"], state["k"])
        inner = state["layers"][1]["grid"][:, state["k"]:-state["k"]]
        return float(np.max(np.max(np.abs(hid), axis=0) / (0.5 * (inner[:, -1] - inner[:, 0]))))


def _regime(ex):
    if ex["verified"]:
        return "verified"
    cv = ex["cv"]
    return "not_pd" if (cv is None or not ex["numbers"].get("pd_valid")) else "pd"


def main(example_dir):
    t_start = time.time()
    X = Exact(example_dir, log=lambda s: print(s, flush=True))
    from src.KAN import config, kan_model, parameters
    from src.KAN.util import _code_version, _g, _json_default

    env = os.environ
    max_steps = int(env.get("SYMCLF_KAN_X_MAX_STEPS", "100000"))
    step0 = float(env.get("SYMCLF_KAN_X_STEP0", "0.05"))
    step_max = float(env.get("SYMCLF_KAN_X_STEP_MAX", "1.0"))
    history = int(env.get("SYMCLF_KAN_X_HISTORY", "30"))
    max_ls = int(env.get("SYMCLF_KAN_X_MAX_LS", "8"))
    c1, c2 = float(env.get("SYMCLF_KAN_X_C1", "1e-4")), float(env.get("SYMCLF_KAN_X_C2", "0.5"))
    screen = env.get("SYMCLF_KAN_X_SCREEN", "1") == "1"
    bundle_max = int(env.get("SYMCLF_KAN_X_BUNDLE", "80"))            # slopes kept
    bundle_checks = int(env.get("SYMCLF_KAN_X_BUNDLE_CHECKS", "120"))  # checks of one bundle phase at most
    bundle_gamma = float(env.get("SYMCLF_KAN_X_BUNDLE_GAMMA", "100"))  # locality floor gamma |dw|^2 of a slope's miss
    bundle_m = float(env.get("SYMCLF_KAN_X_BUNDLE_M", "0.1"))          # keep a step delivering this share of the prediction
    bundle_tol = float(env.get("SYMCLF_KAN_X_BUNDLE_TOL", "1e-7"))     # stop when predicted decrease / loss falls below
    lbfgs_on = env.get("SYMCLF_KAN_X_LBFGS", "1") == "1"
    scale_on = env.get("SYMCLF_KAN_X_SCALE_MOVE", "1") == "1"
    job = env.get("SLURM_JOB_ID", "local")
    runs = env.get("SYMCLF_RUNS_ROOT") or os.path.join(X.example_dir, "runs")
    run_dir = os.path.join(runs, job)
    os.makedirs(os.path.join(run_dir, "states"), exist_ok=True)
    with open(X.config_path) as src_cfg, open(os.path.join(run_dir, "config.yaml"), "w") as dst:
        dst.write(src_cfg.read())
    with open(os.path.join(run_dir, "effective_env.txt"), "w") as handle:
        for key in sorted(env):
            if key.startswith(("SYMCLF_", "NUMBA_", "XLA_", "JAX_", "OMP_", "MKL_", "OPENBLAS_")):
                handle.write(f"{key}={env[key]}\n")
    with open(os.path.join(run_dir, "code_version.txt"), "w") as handle:
        handle.write(_code_version(X.example_dir))
    print(f"KAN exact run {job}: {len(X.applied)} settings from {X.config_path}; records in {run_dir}", flush=True)
    print(f"KAN [{X.n}, {X.H}, 1] G {config.KAN_G} k {config.KAN_K} v_form {config.KAN_V_FORM}; start "
          f"{X.start_file or 'x^T x'}; "
          f"{X.dim} coordinates (units 1 for the slopes of the quadratic form, "
          f"{X.scale_other} for the others); loss = the rule on the check's numbers; L-BFGS history {history}, first "
          f"step {step0}, largest step {step_max}, line search <= {max_ls} checks (c1 {c1}, c2 {c2}), eps "
          f"{X.eps_active}, screening {'on' if screen else 'off'}", flush=True)

    steps_file = os.path.join(run_dir, f"{job}_steps.jsonl")
    verified_file = os.path.join(run_dir, f"{job}_numerically_verified.csv")
    with open(verified_file, "w", newline="") as handle:
        csv.writer(handle).writerow(["step", "fitness", "c_v", "kappa", "sublevel_fraction", "boundary_min",
                                     "w_scale", "fitness_rule", "hjb", "hjb_scale", "state_file"])
    first_verified = [None]

    def point(z):
        """Check one KAN -> (check record, point data, loss from the points, gradient in w, aux)."""
        ex = X.exact(z)
        if ex["dead"] or ex["numbers"].get("status") != "ok" or not np.isfinite(ex["F"]):
            return ex, None, None, None, None
        b_ = X.bundle(ex)
        value, grad, aux = X.value_grad(z, b_)
        return ex, b_, value, grad * X.S, aux

    def save(k, ex):
        state_file = os.path.join("states", f"step_{k}.npz")
        kan_model.save_state(os.path.join(run_dir, state_file), ex["state"], step=k, fitness=ex["F"], z=ex["z"])
        kan_model.save_state(os.path.join(run_dir, f"{job}_champion.npz"), ex["state"], step=k, fitness=ex["F"],
                             z=ex["z"])
        if ex["verified"]:
            if first_verified[0] is None:
                first_verified[0] = k
            with open(verified_file, "a", newline="") as handle:
                csv.writer(handle).writerow([k, ex["F"], ex["cv"], ex["kappa"], ex["volume"], ex["boundary_min"],
                                             ex["w_scale"], ex["F_rule"], ex["hjb"], ex["hjb_scale"], state_file])
        return state_file

    def report(k, ex, b_, value, info, aux_h=None):
        worst = b_["worst"] if b_ is not None else {}
        line = (f"STEP {k} loss={_g(ex['F'], 10)} | check c_v*={_g(ex['cv'], 8)} kappa*={_g(ex['kappa'], 8)} "
                f"numerically_verified={ex['verified']} volume={_g(ex['volume'])} nonquadratic max "
                f"{_g(ex['nonquad_max'], 3)} mean {_g(ex['nonquad_mean'], 3)} | rule {_g(ex['F_rule'], 8)} hjb "
                f"{_g(ex['hjb'], 6)} (scale {_g(ex['hjb_scale'], 4)}, {ex['hjb_points']} points) term "
                f"{_g(ex['hjb_term'], 6)}"
                + f" | worst: PD row {worst.get('pd_stage')} "
                f"r {_g(worst.get('pd_r'))} residual {_g(worst.get('pd_residual'), 3)}; rate row "
                f"{worst.get('rate_kind')} r {_g(worst.get('rate_r'))} |b| {_g(abs(worst['rate_b']) if worst.get('rate_b') is not None else None, 3)} "
                f"u {_g(worst.get('rate_u'))} residual {_g(worst.get('rate_residual'), 3)}")
        if value is not None:
            line += (f" | loss from the points {_g(value, 10)} (diff {_g(value - ex['F'], 3)}; hjb "
                     f"{_g(aux_h[6] if aux_h else None, 6)} diff {_g((aux_h[6] - ex['hjb']) if (aux_h and ex['hjb'] is not None) else None, 2)})")
        if info:
            line += (f" | {info['direction']} alpha {_g(info['alpha'])} max|dw| {_g(info['max_dw'])} checks "
                     f"{info['checks']} screened {info['screened']} predicted {_g(info['predicted'])} actual "
                     f"{_g(info['actual'])}")
        line += (f" | points {ex['Xw'].shape[0]}+{ex['Xr'].shape[0]}+{ex['Xk'].shape[0]} collected "
                 f"{X.acc['w'].shape[0]}+{X.acc['r'].shape[0]}+{X.acc['k'].shape[0]} | check {ex['seconds']:.2f} s, "
                 f"total checks {X.n_checks}, {time.time() - t_start:.0f} s")
        print(line, flush=True)
        state_file = save(k, ex)
        with open(steps_file, "a") as handle:
            handle.write(json.dumps({
                "step": k, "time_s": time.time() - t_start, "fitness": ex["F"], "fitness_rule": ex["F_rule"],
                "hjb": ex["hjb"], "hjb_scale": ex["hjb_scale"], "hjb_points": ex["hjb_points"], "hjb_term": ex["hjb_term"],
                "numerically_verified": ex["verified"],
                "check": ex["numbers"], "grid": ex["grid"], "loss_from_points": value, "worst": worst,
                "nonquadratic_max": ex["nonquad_max"], "nonquadratic_mean": ex["nonquad_mean"],
                "search": info, "points": [ex["Xw"].shape[0], ex["Xr"].shape[0], ex["Xk"].shape[0]],
                "collected": [X.acc["w"].shape[0], X.acc["r"].shape[0], X.acc["k"].shape[0]],
                "checks": X.n_checks, "check_s": ex["seconds"], "hidden_over_grid": X.hidden_over_grid(ex["state"]),
                "state_file": state_file}, default=_json_default) + "\n")

    def line_search(z, F0, d, slope, alpha, tag):
        """Weak Wolfe line search on the check's loss along d (w units), with optional screening.
        Returns (best accepted point or None, checks, screened, trials)."""
        lo_a, hi_a = 0.0, np.inf
        checks = screened = 0
        best = None
        trials = []
        for _ in range(max_ls + 8):
            if checks >= max_ls:
                break
            zt = z + alpha * d * X.S
            if screen:
                lb, _, _ = X.lower(zt)
                if lb > F0 + c1 * alpha * slope:
                    screened += 1
                    hi_a = alpha
                    alpha = 0.5 * (lo_a + hi_a)
                    if alpha * float(np.max(np.abs(d))) < 1e-9:
                        break
                    continue
            ex, b_, value, gw, aux = point(zt)
            checks += 1
            if b_ is not None:
                trials.append((alpha * d, ex["F"], gw))
            if b_ is None or not (ex["F"] <= F0 + c1 * alpha * slope):
                hi_a = alpha
            else:
                cand = (ex, b_, value, gw, aux, alpha)
                if best is None or ex["F"] < best[0]["F"]:
                    best = cand
                if float(gw @ d) < c2 * slope and ex["F"] > 0.0:
                    lo_a = alpha                      # still steep downhill: a longer step
                else:
                    break
            if np.isfinite(hi_a):
                alpha = 0.5 * (lo_a + hi_a)
            else:
                alpha = 2.0 * lo_a
                if alpha * float(np.max(np.abs(d))) > step_max:
                    break
            if alpha * float(np.max(np.abs(d))) < 1e-9:
                break
        return best, checks, screened, trials

    def bundle_phase(z, ex, gw, last_dw, seeds):
        """Proximal bundle steps from z until one is kept (-> the accepted point) or the bundle predicts no decrease
        (-> None).  Each element is (slope g, miss e >= 0 of its linearisation at the current KAN)."""
        F0 = ex["F"]
        G, E = [gw.copy()], [0.0]
        for dw, Ft, gt in seeds:                 # trials of the failed line search seed the bundle
            miss = F0 - (Ft - float(gt @ dw))
            G.append(gt.copy())
            E.append(max(abs(miss), bundle_gamma * float(dw @ dw)))
        g0max = max(float(np.max(np.abs(gw))), 1e-300)
        t_ref = max(last_dw, 1e-3) / g0max       # step length at which stationarity is judged
        t = t_ref
        checks = screened = nulls = 0
        v = 0.0
        resets = turns = 0
        while checks < bundle_checks and turns < 4 * bundle_checks:
            turns += 1                           # bounds the loop also when turns spend no check
            Gm, Em = np.asarray(G), np.asarray(E)
            lam, p = bundle_qp(Gm, Em, t)
            pmax = float(np.max(np.abs(p)))
            if pmax > 0.0 and t * pmax > step_max:
                t = step_max / pmax
                lam, p = bundle_qp(Gm, Em, t)
                pmax = float(np.max(np.abs(p)))
            v = t * float(p @ p) + float(lam @ Em)
            # no descent: the bundle's predicted decrease at the reference length is negligible
            # (a short t alone is not a reason to stop; it is reset below)
            lam_r, p_r = bundle_qp(Gm, Em, t_ref)
            v_ref = t_ref * float(p_r @ p_r) + float(lam_r @ Em)
            if not v_ref > bundle_tol * max(1.0, abs(F0)):
                return None, checks, screened, nulls, v_ref
            if t * pmax < 1e-8:                  # step too short to be informative: restart once
                resets += 1
                if resets > 1:
                    return None, checks, screened, nulls, v_ref
                t = t_ref
                G, E = [gw.copy()], [0.0]
                continue
            dw = -t * p
            zt = z + dw * X.S
            ex_t, b_t, value_t, gw_t, aux_t = point(zt)
            checks += 1
            if b_t is not None and ex_t["F"] <= F0 - bundle_m * v:
                return (ex_t, b_t, value_t, gw_t, aux_t, dw, v), checks, screened, nulls, v
            nulls += 1
            if b_t is None:
                t *= 0.5
                continue
            miss = F0 - (ex_t["F"] - float(gw_t @ dw))
            G.append(gw_t.copy())
            E.append(max(abs(miss), bundle_gamma * float(dw @ dw)))
            if ex_t["F"] - F0 > 10.0 * v:        # far off (another branch of the rule): also shorten the step
                t *= 0.5
            if len(G) > bundle_max:              # keep the current KAN's slope and the smallest misses
                keep = [0] + list(1 + np.argsort(np.asarray(E[1:]))[:bundle_max - 1])
                G, E = [G[i] for i in keep], [E[i] for i in keep]
        return None, checks, screened, nulls, v

    def scale_move(ex, finishing=True):
        """V -> sV: the rule's loss of sV is predicted from V's numbers (scaling laws in scaled_z), so the best s needs
        no check; the move is kept only if the check on sV confirms the decrease.  finishing=True: only when sV is
        predicted to reach the rule's floor (loss 0), so that c_v* is not pinned at its target during training."""
        cv, kappa = ex["cv"], ex["kappa"]
        if not scale_on or cv is None or not np.isfinite(cv) or cv <= 0.0 or kappa is None:
            return None
        rec = {"fitness": ex["F_rule"], "dead": False, "status": "ok", "cv": cv, "kappa": kappa,
               "boundary_min": ex["boundary_min"], "w_scale": ex["w_scale"], "volume": ex["volume"],
               "invalid": float(ex["grid"]["invalid"])}
        cands = [float(config.PEN_CV_TARGET) / cv * (1.0 + 1e-9), 1.5 * float(config.PD_EPS) / cv]
        f_s_rule, s_best = min(((parameters.fitness_at_scale(rec, s_), s_) for s_ in cands), key=lambda t_: t_[0])
        # the cost term is scale-free (it uses the best multiple of V)
        f_s = f_s_rule + ex["hjb_term"]
        if not f_s < ex["F"] - 1e-12 * max(1.0, abs(ex["F"])) or (finishing and f_s_rule != 0.0):
            return None
        got = point(X.scaled_z(ex["z"], s_best))
        if got[1] is None or not got[0]["F"] < ex["F"]:
            return None
        return got + (s_best, f_s)

    # --- step 0 ---------------------------------------------------------------------------------------------
    z = X.z_start.copy()
    ex, b_, value, gw, aux = point(z)
    if b_ is None:
        raise SystemExit(f"the start is not a KAN the check can price: {ex['numbers']}")
    mismatch, ok = X.selftest(z, b_)
    print(f"self-test, forward against reverse derivative (loss, c_v, kappa; 3 directions): largest relative "
          f"difference {mismatch:.2e} -> {'ok' if ok else 'FAULT'}; devices {X.jax.devices()}, XLA_FLAGS "
          f"{os.environ.get('XLA_FLAGS')}", flush=True)
    if not ok:
        raise SystemExit("the derivative of this platform is wrong (forward and reverse mode disagree): not starting")
    report(0, ex, b_, value, None, aux)
    hist = []
    last_dw = step0
    eps = X.eps_active
    stop = "max_steps"
    k = 0
    for k in range(1, max_steps + 1):
        if ex["F"] == 0.0:
            stop = "fitness_floor"
            break
        if (time.time() - t_start) / 3600.0 > config.KAN_MAX_HOURS:
            stop = "max_hours"
            break
        moved = scale_move(ex) if ex["verified"] else None     # a verified KAN short of the c_v target: V -> sV
        if moved is not None:
            ex_n, b_n, value_n, gw_n, aux_n, s_best, f_s = moved
            info = {"direction": f"scale(s {s_best:.6g})", "alpha": 1.0,
                    "max_dw": float(np.max(np.abs((ex_n["z"] - ex["z"]) / X.S))), "checks": 1, "screened": 0,
                    "predicted": f_s - ex["F"], "actual": ex_n["F"] - ex["F"], "slope": 0.0,
                    "history": 0}
            hist = []
            z, ex, b_, value, gw, aux = ex_n["z"], ex_n, b_n, value_n, gw_n, aux_n
            report(k, ex, b_, value, info, aux)
            continue
        # --- the L-BFGS direction (two loops, w units) ---
        q = gw.copy()
        alphas = []
        for s_, y_, r_ in reversed(hist):
            a_ = r_ * float(s_ @ q)
            alphas.append(a_)
            q = q - a_ * y_
        if hist:
            s_, y_, _ = hist[-1]
            q = q * (float(s_ @ y_) / float(y_ @ y_))
        for (s_, y_, r_), a_ in zip(hist, reversed(alphas)):
            q = q + (a_ - r_ * float(y_ @ q)) * s_
        d = -q
        direction = "lbfgs" if hist else "gradient"
        slope = float(gw @ d)
        if not (np.isfinite(slope) and slope < 0.0):
            hist, d, direction = [], -gw, "gradient"
            slope = float(gw @ d)
        if not slope < 0.0:
            d, slope = None, 0.0
        found, info = None, None
        checks = screened = 0
        trials = []
        if not lbfgs_on:
            d = None
        if d is not None:
            dmax = float(np.max(np.abs(d)))
            alpha = (min(1.0, step_max / dmax) if direction == "lbfgs" else min(2.0 * last_dw, step_max) / dmax)
            found, c_, s_cnt, trials = line_search(z, ex["F"], d, slope, alpha, direction)
            checks += c_
            screened += s_cnt
        if found is None:                                  # line search failed: proximal bundle step
            hist = []
            got, c_, s_cnt, nulls, v_pred = bundle_phase(z, ex, gw, last_dw, trials)
            checks += c_
            screened += s_cnt
            if got is None:                                # retry with a clean bundle and the first step length
                X.acc = {"w": np.zeros((0, X.n)), "r": np.zeros((0, X.n)), "k": np.zeros((0, X.n))}
                X._acc_dev = None
                X._accumulate(ex)
                got, c_, s_cnt, n2, v_pred = bundle_phase(z, ex, gw, step0, [])
                checks += c_
                screened += s_cnt
                nulls += n2
            if got is None and ex["verified"]:             # nothing left but the scale: V -> sV
                moved = scale_move(ex, finishing=False)
                if moved is not None:
                    got = moved[:5] + ((moved[0]["z"] - z) / X.S, ex["F"] - moved[6])
                    nulls = -1
            if got is None:
                d_agg, norm, used = X.aggregated(z, b_, aux, eps)
                stop = "no_descent"
                print(f"STEP {k}: no descent: L-BFGS line search failed and the bundle ({nulls} failed trials, "
                      f"{checks} checks) predicts a decrease of {v_pred:.3e}; shortest combination of the slopes of the "
                      f"{used} pieces within {eps:g} of the worst: norm {norm:.4g} -- stopping", flush=True)
                break
            ex_n, b_n, value_n, gw_n, aux_n, s_vec, v_pred = got
            direction, slope, alpha = (f"bundle({nulls} failed)" if nulls >= 0 else "scale (no descent left)"), \
                -v_pred, 1.0
            d = s_vec
            found = (ex_n, b_n, value_n, gw_n, aux_n, 1.0)
        ex_n, b_n, value_n, gw_n, aux_n, alpha = found
        s_vec = alpha * d
        y_vec = gw_n - gw
        sy = float(s_vec @ y_vec)
        same = _regime(ex_n) == _regime(ex)
        if not same:
            hist = []
        elif sy > 1e-10 * float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec)):
            hist.append((s_vec, y_vec, 1.0 / sy))
            hist = hist[-history:]
        info = {"direction": direction, "alpha": alpha, "max_dw": float(np.max(np.abs(s_vec))), "checks": checks,
                "screened": screened, "predicted": alpha * slope, "actual": ex_n["F"] - ex["F"], "slope": slope,
                "history": len(hist)}
        last_dw = max(float(np.max(np.abs(s_vec))), 1e-6)
        z, ex, b_, value, gw, aux = ex_n["z"], ex_n, b_n, value_n, gw_n, aux_n
        report(k, ex, b_, value, info, aux)
    if ex["F"] == 0.0:
        stop = "fitness_floor"
    summary = {"job": job, "stop": stop, "steps": k, "fitness": ex["F"], "fitness_rule": ex["F_rule"], "hjb": ex["hjb"],
               "hjb_scale": ex["hjb_scale"], "hjb_term": ex["hjb_term"], "verified": ex["verified"], "cv": ex["cv"],
               "kappa": ex["kappa"], "volume": ex["volume"], "nonquadratic_max": ex["nonquad_max"],
               "nonquadratic_mean": ex["nonquad_mean"], "first_verified_step": first_verified[0],
               "checks": X.n_checks, "check_seconds": X.check_seconds, "hours": (time.time() - t_start) / 3600.0}
    with open(os.path.join(run_dir, f"{job}_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1, default=_json_default)
    print(f"KAN exact run {job} done: {summary}", flush=True)
    X.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "examples", "cartpole4d_kan"))
