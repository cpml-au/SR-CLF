"""One system, its CLFs and LQR in the same plots: region of attraction, closed-loop cost, V and Vdot, and the graph of
every KAN.

    python tools/kan_compare.py <example folder, examples/<name>_kan> <out folder> <spec> [<spec> ...]
    spec = kan:<label>=<KAN state .npz>          (the first kan: spec is the reference: the starts are in its region)
         | expr:<label>=<json with "expression" and "constants">   (one tree in the GP's syntax)

Controllers: saturated Sontag with m inputs for every CLF (beta = b'R^-1 b, lam = (sqrt(a^2 + x'Qx beta) + a)/(beta + 1e-6),
u = clip(-lam R^-1 b', +-rho), the pipeline's formula) and saturated LQR (K = R^-1 B'P of the linearisation) as the
baseline.  Closed loop: Radau, rtol 1e-7, atol 1e-10, T = 60 s; converged if |x(T)| < 0.02 |x0| or < 1e-3; cost
J = int x'Qx + u'Ru dt.  Region of attraction of a function = its largest sublevel set inside the box with Vdot < -1e-8
under its own controller, on a grid (201^2, 81^3, 41^4, 13^n above), all faces.  The 20 starts are grid points inside
the region of the first kan: spec (seed 10).
Pages: region, one trajectory, cost bars, cost table, V slices and closed-loop Vdot of every function, then the graph
and the edges of every KAN (phi_ij(y) = sb_ij silu(y) + ss_ij S_ij(y), drawn over the input's range).
Outputs in <out folder>: <name>_all_clfs_vs_LQR.pdf, the pages as .png, summary.json, kan_graph_<k>.json."""
import importlib, itertools, json, os, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE, OUT, SPECS = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3:]
SYS_EX = re.sub(r"_kan$", "", os.path.basename(EXAMPLE))
sys.path[:0] = [ROOT, EXAMPLE]
from src.KAN import settings
settings.apply(os.path.join(EXAMPLE, "config.yaml"), quiet=True)
import src.KAN
src.KAN.apply_numba_cache_dir()
from src.KAN import config, evalkan, kan_model, rule
from src.KAN.encode import program_arrays

L2 = importlib.import_module(f"systems.{config.SYSTEM}")
N, M = L2.N_STATES, L2.N_INPUTS
BOX = np.array(config.box(), float); QM = np.asarray(L2.Q_MATRIX, float); RM = np.asarray(L2.R_MATRIX, float); RI = np.linalg.inv(RM)
U_MAX = float(config.RHO); T_END, DT = 60.0, 1e-3; SEED, N_IC = 10, 20
SONTAG_REG = 1e-6
NG = {2: 201, 3: 81, 4: 41}.get(N, 13)
names = getattr(L2, "STATE_NAMES", tuple(f"x{i + 1}" for i in range(N)))
labels = [f"$x_{i + 1}$" + ("" if nm == f"x{i + 1}" else f" ({nm})") for i, nm in enumerate(names)]
LIM = max(5.0, 4.0 * float(np.linalg.norm(BOX)))
xs = sp.symbols(f"x1:{N + 1}")
F, G = L2.fSR(*xs), L2.GSR(*xs)
ff = [sp.lambdify(xs, e, "numpy") for e in F]; gg = [[sp.lambdify(xs, G[i, k], "numpy") for k in range(M)] for i in range(N)]
ev = lambda fn, X: np.broadcast_to(np.asarray(fn(*X.T), float), (X.shape[0],))
def fields(X):
    d = np.stack([ev(e, X) for e in ff], 1)
    g = np.stack([np.stack([ev(gg[i][k], X) for k in range(M)], 1) for i in range(N)], 1)     # (P, N, M)
    return d, g
zero = {s: 0 for s in xs}
A = np.array(F.jacobian(list(xs)).subs(zero), float); B = np.array(G.subs(zero), float).reshape(N, M)
P = solve_continuous_are(A, B, QM, RM); K = RI @ B.T @ P

# ---- the functions ----------------------------------------------------------------------------------------------
CLFS = []          # dicts: name, kind, W(X), grad(X), note
def add_kan(label, path):
    state = kan_model.load_state(path)
    assert int(state["width"][1]) == config.KAN_H, f"set SYMCLF_KAN_WIDTH_HIDDEN={state['width'][1]} for {path}"
    prog = program_arrays(state, None, N)
    def wg(X):
        X = np.ascontiguousarray(np.atleast_2d(np.asarray(X, float)))
        _, Wv, Gr = evalkan.lattice_vgrad(*prog, X)
        return Wv, Gr
    run = os.path.basename(os.path.dirname(os.path.abspath(path))); note = None
    sm = os.path.join(os.path.dirname(os.path.abspath(path)), f"{run}_summary.json")
    rec = (json.load(open(sm)).get("champion", {}) or {}).get("record") if os.path.exists(sm) else None
    if rec and "cv" in rec and "scale" in np.load(path, allow_pickle=False).files:     # a CMA champion: its record, at its scale
        note = f"rule {rec['fitness']:.4g}, c_v* {rec['cv']:.4g}, kappa* {rec['kappa']:.4g} (its run's record, at its scale)"
    else:
        o = rule.fitness_fixed_constants(state, None)
        note = f"rule {float(o['fitness']):.4g}, c_v* {float(o['check']['cv']):.4g}, kappa* {float(o['check']['kappa']):.4g}, verified {o['numerically_verified']}"
    CLFS.append(dict(name=label, kind="kan", W=lambda X: wg(X)[0], grad=lambda X: wg(X)[1], note=note, path=path))
def add_expr(label, path):
    """expr:<label>=<json with "expression" (the GP's syntax) and "constants">: one tree of a GP run's records."""
    rec = json.load(open(path))
    it = iter(float(c) for c in rec["constants"])
    txt = re.sub(r"\ba\b", lambda m_: f"sp.Float({next(it)!r}, 17)", rec["expression"])
    env = {"add": lambda p, q: p + q, "sub": lambda p, q: p - q, "mul": lambda p, q: p * q, "neg": lambda p: -p,
           "sin": sp.sin, "exp": sp.exp, "aq": lambda p, q: p / sp.sqrt(1 + q**2), "sp": sp, **{f"x{i + 1}": xs[i] for i in range(N)}}
    V = eval(txt, env); fV = sp.lambdify(xs, V, "numpy"); V0 = float(fV(*[0.0] * N)); fg = [sp.lambdify(xs, sp.diff(V, s_), "numpy") for s_ in xs]
    CLFS.append(dict(name=label, kind="gp", W=(lambda X, fV=fV, V0=V0: ev(fV, X) - V0),
                     grad=(lambda X, fg=fg: np.stack([ev(g_, X) for g_ in fg], 1)), note=rec.get("note", "")))
for spec in SPECS:
    if spec.startswith("expr:"):
        lab, path = spec[5:].split("=", 1); add_expr(lab.replace("_", " "), path)
    else:
        assert spec.startswith("kan:"), spec
        lab, path = spec[4:].split("=", 1); add_kan(lab.replace("_", " "), path)
REF = next(i for i, c in enumerate(CLFS) if c["kind"] == "kan")
for c in CLFS: print(f"{c['name']}: {c['note']}", flush=True)

def make_ctrl(c):
    def u(X):
        d, g = fields(X); Gr = c["grad"](X); a = np.sum(Gr * d, 1); b = np.einsum("pi,pik->pk", Gr, g)
        beta = np.einsum("pk,kl,pl->p", b, RI, b); den = beta + SONTAG_REG; live = den > 0.0
        lam = np.where(live, (np.sqrt(a * a + np.einsum("pi,ij,pj->p", X, QM, X) * beta) + a) / np.where(live, den, 1.0), 0.0)
        return np.clip(-lam[:, None] * (b @ RI.T), -U_MAX, U_MAX), d, g
    return u
def u_lqr(X):
    d, g = fields(X); return np.clip(-(X @ K.T), -U_MAX, U_MAX), d, g
def simulate_radau(step, cost, X0, t_eval, limit):
    """Closed loop of step(X) -> (xdot (P, N), u (P, M)) from each row of X0 with the running cost cost(X, u); a
    trajectory stops when |x| > limit.  -> (trajectories, inputs, J, finished, converged, |x(T)|) on t_eval."""
    X0 = np.atleast_2d(np.asarray(X0, float)); n, N_ = X0.shape
    traj = np.full((len(t_eval), n, N_), np.nan); uu = None; J = np.zeros(n); alive = np.ones(n, bool)
    for q in range(n):
        def f(t, z):
            x = z[:N_][None]; xd, u = step(x)
            return np.concatenate([np.asarray(xd, float)[0], [float(np.asarray(cost(x, u))[0])]])
        def esc(t, z):
            return limit - np.linalg.norm(z[:N_])
        esc.terminal = True
        sol = solve_ivp(f, (t_eval[0], t_eval[-1]), np.concatenate([X0[q], [0.0]]), method="Radau", t_eval=t_eval,
                        rtol=1e-7, atol=1e-10, events=esc)
        k = sol.y.shape[1]
        traj[:k, q] = sol.y[:N_].T
        J[q] = sol.y[N_, -1] if k else np.nan
        alive[q] = bool(sol.status == 0 and k == len(t_eval) and np.all(np.isfinite(sol.y)))
        us = np.asarray(step(traj[:k, q])[1], float) if k else np.zeros((0,))
        if uu is None:
            uu = np.full((len(t_eval), n) + us.shape[1:], np.nan)
        uu[:k, q] = us
    last = np.array([traj[np.max(np.where(np.all(np.isfinite(traj[:, q]), 1))[0]), q] for q in range(n)])
    n0, nT = np.linalg.norm(X0, axis=1), np.linalg.norm(last, axis=1)
    conv = alive & ((nT < 0.02 * n0) | (nT < 1e-3))
    return traj, uu, J, alive, conv, nT
def simulate(ctrl, X0):
    def step(X):
        u, d, g = ctrl(X); return d + np.einsum("pik,pk->pi", g, u), u
    t_eval = np.linspace(0.0, T_END, int(round(T_END / DT)) // 10 + 1)
    return simulate_radau(step, lambda X, u: np.einsum("pi,ij,pj->p", X, QM, X) + np.einsum("pk,kl,pl->p", u, RM, u), X0, t_eval, LIM)
ALL = [dict(name="LQR", kind="lqr", W=lambda X: np.einsum("ij,jk,ik->i", X, P, X), grad=lambda X: 2 * X @ P, note="x'Px", ctrl=u_lqr)]
for c in CLFS: c["ctrl"] = make_ctrl(c); ALL.append(c)
COL = ["#7b3fa0", "#e08a00", "#1f77b4", "#2ca02c", "#d62728", "#8c564b", "#17becf"]
for i, c in enumerate(ALL): c["col"] = COL[0] if c["kind"] == "lqr" else COL[1 + (i - 1) % (len(COL) - 1)]
REFA = REF + 1

# ---- the grid: values, Vdot, regions ------------------------------------------------------------------------------
os.makedirs(OUT, exist_ok=True)
ax = [np.linspace(-h, h, NG) for h in BOX]
idx = np.stack(np.meshgrid(*[np.arange(NG)] * N, indexing="ij"), -1).reshape(-1, N)
for c in ALL: c["Wg"] = np.empty(len(idx)); c["Vd"] = np.empty(len(idx))
for s0 in range(0, len(idx), 100000):
    X = np.stack([ax[i][idx[s0:s0 + 100000, i]] for i in range(N)], 1)
    for c in ALL:
        u, d, g = c["ctrl"](X); c["Wg"][s0:s0 + len(X)] = c["W"](X)
        c["Vd"][s0:s0 + len(X)] = np.sum(c["grad"](X) * (d + np.einsum("pik,pk->pi", g, u)), 1)
bmask = np.any((idx == 0) | (idx == NG - 1), 1); origin = np.all(idx == NG // 2, 1)
for c in ALL:
    hi = float(np.min(c["Wg"][bmask])); bad = ((c["Vd"] >= -1e-8) | ~np.isfinite(c["Vd"]) | (c["Wg"] <= 0)) & ~origin
    c["c_roa"] = min(hi, float(np.min(c["Wg"][bad]))) if bad.any() else hi
    c["roa"] = 100 * float(np.mean(c["Wg"] < c["c_roa"])); c["bad"] = int(np.sum((c["Vd"] >= -1e-8) & ~origin))
    print(f"{c['name']}: c_roa {c['c_roa']:.6g}, ROA {c['roa']:.4f} % of box, grid points with Vdot >= 0: {c['bad']}", flush=True)
ref = ALL[REFA]
inside = np.flatnonzero((ref["Wg"] < ref["c_roa"]) & ~origin)
if inside.size >= 1:
    pick = np.random.default_rng(SEED).choice(inside, size=min(N_IC, inside.size), replace=False); ic_note = f"inside the region of {ref['name']}"
else:
    pick = np.random.default_rng(SEED).choice(np.flatnonzero(~origin), size=N_IC, replace=False); ic_note = f"in the box (the region of {ref['name']} holds no grid point)"
N_IC = int(pick.size); ICs = np.stack([ax[i][idx[pick, i]] for i in range(N)], 1)
for c in ALL:
    c["ic_in"] = c["Wg"][pick] < c["c_roa"]
    c["one"] = simulate(c["ctrl"], ICs[:1]); c["all"] = simulate(c["ctrl"], ICs)
    print(f"{c['name']}: converged {int(c['all'][4].sum())}/{N_IC}, mean J {np.nanmean(c['all'][2]):.5g}", flush=True)
t = np.arange(0, int(round(T_END / DT)) // 10 + 1) * 10 * DT
shape = (NG,) * N; planes = list(itertools.combinations(range(N), 2))
ROWS, COLS = {1: (1, 1), 3: (1, 3), 6: (2, 3)}.get(len(planes), (3, 5))
def sl(A3, i, j):
    s = [NG // 2] * N; s[i] = slice(None); s[j] = slice(None); return A3.reshape(shape)[tuple(s)].T
def axes(w, h):
    fig, axs = plt.subplots(ROWS, COLS, figsize=(w * COLS, h * ROWS)); return fig, np.atleast_1d(axs).ravel()
plt.rcParams.update({"font.size": 11}); pages = []
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".png"), dpi=150); plt.close(fig); pages.append(name)
LS = ["dashed", (0, (5, 1, 1, 1)), "solid", "dashdot", (0, (1, 1)), (0, (3, 1, 1, 1, 1, 1)), "dotted"]

# ---- page: regions of attraction ----
fig, axs = axes(6.2 if N <= 4 else 5.6, 5.4 if N <= 4 else 5.0)
for a_, (i, j) in zip(axs, planes):
    Xi, Yj = np.meshgrid(ax[i], ax[j]); Wc = sl(ref["Wg"], i, j)
    cf = a_.contourf(Xi, Yj, Wc, 12, alpha=0.3, cmap="coolwarm"); a_.contour(Xi, Yj, Wc, 12, linewidths=0.3, colors="k")
    for q, c in enumerate(ALL):
        S = sl(c["Wg"], i, j)
        if np.nanmin(S) < c["c_roa"] < np.nanmax(S): a_.contour(Xi, Yj, S, [c["c_roa"]], colors=[c["col"]], linewidths=2.6, linestyles=[LS[q % len(LS)]])
    a_.set_xlabel(labels[i]); a_.set_ylabel(labels[j]); fig.colorbar(cf, ax=a_, label=f"V of {ref['name']}")
hs = [plt.Line2D([], [], color=c["col"], ls=LS[q % len(LS)], lw=2.6, label=f"{c['name']}: {c['roa']:.4g} % of box") for q, c in enumerate(ALL)]
fig.legend(handles=hs, loc="upper center", ncol=min(len(ALL), 3), fontsize=10, framealpha=0.95)
fig.suptitle(f"{SYS_EX}: region of attraction = largest sublevel set inside the box with Vdot < 0 ({NG}^{N} grid); slices through the origin", y=1.0 + 0.04 * (1 + (len(ALL) - 1) // 3), fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp_roa.png"), dpi=150, bbox_inches="tight"); plt.close(fig); pages.append("cmp_roa")

# ---- page: one trajectory, every state and input, every controller ----
npan = N + M; cols = min(npan, 4); rows = (npan + cols - 1) // cols
fig, axs2 = plt.subplots(rows, cols, figsize=(5.4 * cols, 3.8 * rows)); axs2 = np.atleast_1d(axs2).ravel()
for q, c in enumerate(ALL):
    tr, uu, J_ = c["one"][0], c["one"][1], c["one"][2]
    uu = uu.reshape(uu.shape[0], uu.shape[1], -1)
    for k in range(N): axs2[k].plot(t, tr[:, 0, k], color=c["col"], ls=LS[q % len(LS)], lw=2.0, label=c["name"])
    for k in range(M): axs2[N + k].plot(t, uu[:, 0, k], color=c["col"], ls=LS[q % len(LS)], lw=2.0, label=f"{c['name']}: J = {J_[0]:.4g}" + ("" if c["one"][4][0] else " (not converged)"))
for k in range(N): axs2[k].set_title(labels[k]); axs2[k].set_xlim(0, 20); axs2[k].set_xlabel("t (s)"); axs2[k].grid(alpha=0.3)
for k in range(M): axs2[N + k].set_title(f"input $u_{k + 1}$"); axs2[N + k].set_xlim(0, 5); axs2[N + k].set_xlabel("t (s)"); axs2[N + k].grid(alpha=0.3)
axs2[N].legend(fontsize=8, title=r"cost $J=\int x'Qx+u'Ru\,dt$"); axs2[0].legend(fontsize=8)
for k in range(npan, len(axs2)): axs2[k].axis("off")
fig.suptitle(f"{SYS_EX}: one start, x0 = (" + ", ".join(f"{v:.3g}" for v in ICs[0]) + f"), {ic_note}", fontsize=11)
save(fig, "cmp_time_response")

# ---- page: cost bars ----
fig, a_ = plt.subplots(figsize=(max(12, 0.9 * N_IC + 2), 5.5)); xq = np.arange(N_IC); w = 0.8 / len(ALL)
for q, c in enumerate(ALL):
    J_, cv = c["all"][2], c["all"][4]; off = (q - (len(ALL) - 1) / 2) * w
    a_.bar(xq + off, np.where(cv, J_, np.nan), w * 0.92, color=c["col"], edgecolor="white", label=c["name"], hatch="//" if c["kind"] == "lqr" else None)
    for s in range(N_IC):
        if not cv[s]: a_.text(s + off, 0, "x", color=c["col"], ha="center", fontsize=11)
a_.set_xticks(xq); a_.set_xticklabels([f"IC{s + 1}" for s in xq], rotation=45); a_.set_ylabel("total cost J (x = not converged)"); a_.set_yscale("log")
a_.legend(fontsize=9); a_.grid(axis="y", ls="--", alpha=0.5); a_.set_title(f"{SYS_EX}: cost over the {N_IC} starts (seed 10, {ic_note}); log scale")
save(fig, "cmp_cost")

# ---- page: table ----
lq = ALL[0]; fig, a_ = plt.subplots(figsize=(max(11, 2.6 * len(ALL) + 5), 0.33 * (N_IC + 9) + 1.5)); a_.axis("off")
rows_ = [[f"IC{s + 1}", "(" + ", ".join(f"{v:.3g}" for v in ICs[s]) + ")"] + [f"{c['all'][2][s]:.4g}" + ("" if c["all"][4][s] else " (x)") + ("" if c["ic_in"][s] else " *") for c in ALL] for s in range(N_IC)]
def mean_ratio(c):
    both = c["all"][4] & lq["all"][4]
    return f"{np.mean(c['all'][2][both]) / np.mean(lq['all'][2][both]):.3g} x" if both.any() else "-"
rows_ += [["converged", ""] + [f"{int(c['all'][4].sum())}/{N_IC}" for c in ALL],
          ["mean J / LQR's (starts both converge from)", ""] + [mean_ratio(c) for c in ALL],
          ["worst J / LQR's", ""] + [(f"{np.nanmax((c['all'][2] / lq['all'][2])[c['all'][4] & lq['all'][4]]):.3g} x" if (c['all'][4] & lq['all'][4]).any() else "-") for c in ALL],
          ["region of attraction (% of box)", ""] + [f"{c['roa']:.4g}" for c in ALL],
          ["grid points with Vdot >= 0", ""] + [str(c["bad"]) for c in ALL]]
tb = a_.table(cellText=rows_, colLabels=["start", "x0"] + [c["name"] for c in ALL], loc="center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.25)
a_.set_title(f"{SYS_EX}: J = int x'Qx + u'Ru dt, T = 60 s (Radau), |u_k| <= {U_MAX:g}, Sontag regulariser {SONTAG_REG:g}; (x) not converged; * the start is outside that function's own region\n"
             + "\n".join(f"{c['name']}: {c['note']}" for c in CLFS), fontsize=8)
save(fig, "cmp_cost_table")

# ---- pages: V slices and closed-loop Vdot of every function ----
for q, c in enumerate(ALL):
    fig, axs = axes(5.2, 4.4)
    for a_, (i, j) in zip(axs, planes):
        Xi, Yj = np.meshgrid(ax[i], ax[j]); S = sl(c["Wg"], i, j); cf = a_.contourf(Xi, Yj, S, 30, cmap="coolwarm")
        a_.contour(Xi, Yj, S, 15, colors="k", linewidths=0.3); a_.set_xlabel(labels[i]); a_.set_ylabel(labels[j]); fig.colorbar(cf, ax=a_, shrink=0.8)
    fig.suptitle(f"{SYS_EX}: V - V(0) of {c['name']}", fontsize=11); save(fig, f"cmp_V_{q}")
    fig, axs = axes(5.2, 4.4)
    for a_, (i, j) in zip(axs, planes):
        D = sl(c["Vd"], i, j); S = np.sign(D) * np.log10(1 + 1e3 * np.abs(D)); vm = max(float(np.nanmax(np.abs(S))), 1e-9)
        Xi, Yj = np.meshgrid(ax[i], ax[j]); cf = a_.contourf(Xi, Yj, S, 40, cmap="coolwarm", vmin=-vm, vmax=vm)
        if np.nanmax(D) > 0: a_.contour(Xi, Yj, D, [0.0], colors="k", linewidths=1.5)
        a_.set_xlabel(labels[i]); a_.set_ylabel(labels[j]); fig.colorbar(cf, ax=a_, shrink=0.8)
    fig.suptitle(f"{SYS_EX}: closed-loop Vdot of {c['name']} (sign log10(1 + 1e3|Vdot|); black: Vdot = 0)", fontsize=11); save(fig, f"cmp_Vdot_{q}")


# ---- pages: the graph and the edges of every KAN ----
def kan_graph(path, tag, q):
    """The graph of one KAN state (nodes of the layers [n, H, 1], each edge with its function phi_ij on it) and the
    same edge functions large, with the spline knots.  Layer-1 edges over the box (the inner knots of the layer-1
    grids are +-box); layer-2 edges over the range of their hidden node on 200,000 uniform points of the box plus
    the corners.  Edge opacity = std of phi_ij over those points relative to the largest edge of the layer."""
    state = kan_model.load_state(path)
    k, Gk = state["k"], state["G"]
    l1, l2 = state["layers"]
    n_in, H = l1["sb"].shape
    box = l1["grid"][:, -k - 1]
    assert np.allclose(-box, l1["grid"][:, k])
    T1 = kan_model.layer_tables(l1, k)[1]; T2 = kan_model.layer_tables(l2, k)[1]
    h0 = kan_model.derived(state)["h0"]                       # hidden values at x = 0

    def phi(layer, T, y):
        """phi (batch, in, out) of one layer at inputs y (batch, in)."""
        S = kan_model.spline_eval(T, layer["grid"], y)[0]
        return layer["sb"][None] * kan_model.silu(y)[:, :, None] + layer["ss"][None] * S

    rng = np.random.default_rng(0)
    X = rng.uniform(-1.0, 1.0, size=(200000, n_in)) * box
    corners = np.array([[s * b for s, b in zip(signs, box)] for signs in np.ndindex(*(2,) * n_in)]) * 1.0
    corners = np.where(corners == 0.0, -box, corners)
    X = np.vstack([X, corners, np.zeros((1, n_in))])
    P1 = phi(l1, T1, X)                                       # (N, n_in, H)
    Hs = P1.sum(axis=1)                                       # hidden node values (N, H)
    P2 = phi(l2, T2, Hs)                                      # (N, H, 1)
    score1 = P1.std(axis=0); score2 = P2[:, :, 0].std(axis=0)
    hmin, hmax = Hs.min(axis=0), Hs.max(axis=0)
    kan0 = P2[-1, :, 0].sum()
    NP = 301
    xr = [np.linspace(-b, b, NP) for b in box]
    C1 = phi(l1, T1, np.stack(xr, axis=1))                    # C1[:, j, i] = phi_ji(x_j)
    hr = [np.linspace(lo, hi, NP) for lo, hi in zip(hmin, hmax)]
    C2 = phi(l2, T2, np.stack(hr, axis=1))[:, :, 0]           # C2[:, i] = phi_i(h_i)
    knots1 = l1["grid"][:, k:-k]; knots2 = l2["grid"][:, k:-k]
    alpha1 = np.clip(score1 / score1.max(), 0.06, 1.0); alpha2 = np.clip(score2 / score2.max(), 0.06, 1.0)

    fig = plt.figure(figsize=(30, 11))
    gx = fig.add_axes([0, 0, 1, 1]); gx.set_xlim(0, 1); gx.set_ylim(-0.22, 2.32); gx.axis("off")
    widths = [n_in, H, 1]
    node_x = [np.array([(i + 0.5) / w_ for i in range(w_)]) for w_ in widths]
    node_y = [0.0, 1.0, 2.0]
    W_IM, H_IM, Y_IM, LEVEL = 0.022, 0.10, [0.5, 1.5], [-0.22, 2.32]

    def draw_layer(l, curves, scores, alphas, yr, knots, labels_lo, labels_hi, zero_at):
        n_i, n_o = widths[l], widths[l + 1]
        for i in range(n_i):
            for j in range(n_o):
                xm = (i * n_o + j + 0.5) / (n_i * n_o); a = float(alphas[i, j])
                gx.plot([node_x[l][i], xm], [node_y[l], Y_IM[l] - H_IM * 1.1], color="k", lw=1.6, alpha=a, zorder=1)
                gx.plot([xm, node_x[l + 1][j]], [Y_IM[l] + H_IM * 1.1, node_y[l + 1]], color="k", lw=1.6, alpha=a, zorder=1)
                fy = (Y_IM[l] - LEVEL[0]) / (LEVEL[1] - LEVEL[0])
                ins = fig.add_axes([xm - W_IM / 2, fy - H_IM / 2 / (LEVEL[1] - LEVEL[0]), W_IM, H_IM / (LEVEL[1] - LEVEL[0])])
                ins.plot(yr[i], curves[:, i, j] if curves.ndim == 3 else curves[:, i], color="#1f4e9c", lw=1.8)
                ins.axhline(0.0, color="0.75", lw=0.5); ins.axvline(zero_at[i], color="0.75", lw=0.5)
                for t_ in knots[i]:
                    ins.axvline(t_, color="0.9", lw=0.4, zorder=0)
                ins.set_xlim(yr[i][0], yr[i][-1]); ins.set_xticks([]); ins.set_yticks([])
                for s in ins.spines.values():
                    s.set_linewidth(0.6); s.set_alpha(max(a, 0.3))
                ins.set_title(f"{(scores[i, j] if scores.ndim == 2 else scores[i]):.1e}", fontsize=6, pad=1.5)
                ins.text(0.02, 0.02, labels_lo[i], transform=ins.transAxes, fontsize=4.5, color="0.4", ha="left", va="bottom")
                ins.text(0.98, 0.02, labels_hi[i], transform=ins.transAxes, fontsize=4.5, color="0.4", ha="right", va="bottom")

    draw_layer(0, C1, score1, alpha1, xr, knots1, [f"{-b:.3g}" for b in box], [f"{b:.3g}" for b in box], np.zeros(n_in))
    draw_layer(1, C2[:, :, None], score2[:, None], alpha2[:, None], hr, knots2,
               [f"{lo:.2g}" for lo in hmin], [f"{hi:.2g}" for hi in hmax], h0)
    for l, w_ in enumerate(widths):
        gx.scatter(node_x[l], [node_y[l]] * w_, s=160, color="k", zorder=3)
    for j in range(n_in):
        gx.text(node_x[0][j], node_y[0] - 0.08, f"$x_{j + 1}$", ha="center", va="top", fontsize=14)
    for i in range(H):
        gx.text(node_x[1][i] + 0.006, node_y[1] + 0.045, f"$h_{i + 1}$", ha="left", va="bottom", fontsize=11)
        gx.text(node_x[1][i], node_y[1] - 0.06, f"[{hmin[i]:.2g}, {hmax[i]:.2g}]", ha="center", va="top", fontsize=7, color="0.35")
    gx.text(node_x[2][0] + 0.006, node_y[2] + 0.02, "KAN(x)", ha="left", va="bottom", fontsize=14)
    form = "W(x) = KAN(x) - KAN(0) - grad KAN(0) . x" if state["v_form"] == "nolinear" else "W(x) = KAN(x) - KAN(0)"
    gx.text(0.5, 2.24, f"{tag}: KAN [{n_in}, {H}, 1], cubic B-splines on G = {Gk} intervals per edge, "
            f"phi(y) = sb silu(y) + ss S(y);   {form};   KAN(0) = {kan0:.4g}", ha="center", va="bottom", fontsize=13)
    gx.text(0.5, -0.19, "edge plot: phi_ij over the input's range in the box (grey verticals = the knots, y-axis per plot); "
            "number above = std of phi_ij over 200,000 uniform points of the box; line opacity = std relative to the layer's largest edge",
            ha="center", va="bottom", fontsize=10, color="0.3")
    fig.savefig(os.path.join(OUT, f"kan_graph_{q}.png"), dpi=170); plt.close(fig); pages.append(f"kan_graph_{q}")

    fig, axs = plt.subplots(n_in + 1, H, figsize=(3.0 * H, 2.4 * (n_in + 1)), squeeze=False)
    for j in range(n_in):
        for i in range(H):
            a_ = axs[j, i]; a_.plot(xr[j], C1[:, j, i], color="#1f4e9c", lw=1.6)
            for t_ in knots1[j]:
                a_.axvline(t_, color="0.88", lw=0.6, zorder=0)
            a_.axhline(0, color="0.7", lw=0.5); a_.axvline(0, color="0.7", lw=0.5)
            a_.set_title(f"$\\varphi$: $x_{j + 1} \\to h_{i + 1}$   std {score1[j, i]:.2e}", fontsize=9)
            a_.tick_params(labelsize=7); a_.set_xlim(-box[j], box[j])
    for i in range(H):
        a_ = axs[n_in, i]; a_.plot(hr[i], C2[:, i], color="#8c2d04", lw=1.6)
        for t_ in knots2[i]:
            a_.axvline(t_, color="0.88", lw=0.6, zorder=0)
        a_.axhline(0, color="0.7", lw=0.5); a_.axvline(h0[i], color="0.7", lw=0.5, ls="--")
        a_.set_title(f"$\\varphi$: $h_{i + 1} \\to$ KAN   std {score2[i]:.2e}", fontsize=9)
        a_.tick_params(labelsize=7); a_.set_xlim(hmin[i], hmax[i])
    fig.suptitle(f"{tag}: the {n_in * H} layer-1 edges (rows: input, columns: hidden node) over the box and the {H} layer-2 edges "
                 f"over their hidden node's range (dashed = the value at x = 0); grey verticals = the {Gk + 1} knots", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT, f"kan_edges_{q}.png"), dpi=130); plt.close(fig); pages.append(f"kan_edges_{q}")
    json.dump({"state": path, "width": [n_in, H, 1], "G": Gk, "k": k, "v_form": state["v_form"], "box": box.tolist(),
               "kan0": float(kan0), "h0": h0.tolist(), "h_min": hmin.tolist(), "h_max": hmax.tolist(),
               "edge_std_layer1": score1.tolist(), "edge_std_layer2": score2.tolist()},
              open(os.path.join(OUT, f"kan_graph_{q}.json"), "w"), indent=1)


for q, c in enumerate(ALL):
    if c["kind"] == "kan":
        kan_graph(c["path"], c["name"], q)

pdfname = os.path.join(OUT, f"{SYS_EX}_all_clfs_vs_LQR.pdf")
with PdfPages(pdfname) as pdf:
    for name in pages:
        img = mpimg.imread(os.path.join(OUT, name + ".png")); h, w_ = img.shape[:2]
        fig = plt.figure(figsize=(11, 11 * h / w_)); plt.imshow(img); plt.axis("off"); pdf.savefig(fig, bbox_inches="tight", dpi=150); plt.close(fig)
summary = {"system": SYS_EX, "sontag_reg": SONTAG_REG, "grid": f"{NG}^{N}", "ic_note": ic_note, "n_ic": N_IC, "ICs": ICs.tolist(), "pdf": pdfname,
           "functions": [dict(name=c["name"], kind=c["kind"], note=c["note"], c_roa=c["c_roa"], roa_pct=c["roa"], vdot_nonneg_pts=c["bad"],
                              converged=int(c["all"][4].sum()), J=c["all"][2].tolist(), converged_each=c["all"][4].tolist(),
                              ic_inside_own_region=c["ic_in"].tolist(), mean_J_ratio_to_LQR=mean_ratio(c)) for c in ALL]}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps({"pdf": pdfname, "functions": [{k: f[k] for k in ("name", "roa_pct", "converged", "mean_J_ratio_to_LQR", "vdot_nonneg_pts")} for f in summary["functions"]]}, indent=1))
