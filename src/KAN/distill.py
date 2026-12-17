"""Distil a trained KAN into one closed-form formula.

    python -m src.KAN.distill <example folder> <KAN state .npz> --n <samples> [--seed 0] [--out <folder>]
        [--symbols add,sub,mul,aq,sin,exp,constant,variable] [--max-length 100] [--max-depth 25]
        [--population 2000] [--generations 200] [--time-limit 1800]

V of the KAN is sampled at N points drawn uniformly in the box (seeded).  PyOperon
(pyoperon.sklearn.SymbolicRegressor, objectives mse and length, restricted to primitives the GP can write) fits
V / std(V) as a function of x / box; it uses SLURM_CPUS_PER_TASK threads (default 4).  Every formula F on its Pareto
front is converted to a GP tree as V_F(x) = F(x) - F(0) - grad F(0).x, which has zero value and zero gradient at the
origin, and is evaluated on points it has not seen: R^2 on 200,000 fresh uniform points, and the relative error
against the KAN on a regular grid of the box (21 points per axis up to four states, 7 above).  Three formulas are
passed to the GP pipeline's check and rule (src/CPU/rule.py): the most accurate, the shortest with R^2 >= 0.999 and
the shortest with R^2 >= 0.99.

Writes <out>/distill_n<N>_s<seed>.json (default <out>: a folder distill next to the state file) and prints one line
per selected formula.
"""
import argparse, json, os, sys, time
import numpy as np, sympy as sp

from src.KAN import tree as E


def main(example_dir, path, n_samples, seed=0, out=None, symbols="add,sub,mul,aq,sin,exp,constant,variable", max_length=100,
         population=2000, generations=200, time_limit=1800, max_depth=25):
    """Fit, convert, evaluate and check the formulas of one distillation (see the module docstring)."""
    example_dir, path = os.path.abspath(example_dir), os.path.abspath(path)
    for p in (example_dir, E.ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    from src.KAN import settings

    settings.apply(os.path.join(example_dir, "config.yaml"), quiet=True)
    import src.KAN

    src.KAN.apply_numba_cache_dir()
    from src.KAN import config, evalkan, kan_model
    from src.KAN.encode import program_arrays
    from pyoperon.sklearn import SymbolicRegressor

    out = os.path.join(os.path.dirname(path), "distill") if out is None else os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    box = np.asarray(config.box(), float)
    n = len(box)
    state = kan_model.load_state(path)
    arrays = program_arrays(state, None, n)
    kan = lambda X: evalkan.lattice_eval(*arrays, np.ascontiguousarray(X))[0]

    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, (n_samples, n)) * box
    y = kan(X)
    Xt = np.random.default_rng(10_000 + seed).uniform(-1.0, 1.0, (200_000, n)) * box       # never shown to PyOperon
    yt = kan(Xt)
    G = np.stack(np.meshgrid(*[np.linspace(-b, b, 21 if n <= 4 else 7) for b in box], indexing="ij"), -1).reshape(-1, n)
    G = G[np.sum((G / box) ** 2, axis=1) > 1e-18]
    yg = kan(G)
    sy = float(np.std(y))

    start = time.time()
    reg = SymbolicRegressor(allowed_symbols=symbols, population_size=population, pool_size=population,
                            generations=generations, max_length=max_length, objectives=["mse", "length"],
                            optimizer_iterations=5, max_depth=max_depth, max_evaluations=10 ** 9, max_time=time_limit, random_state=seed,
                            n_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    reg.fit(X / box, y / sy)
    seconds = time.time() - start

    xs = sp.symbols(f"x1:{n + 1}")
    leaves = {s: ("x", i) for i, s in enumerate(xs)}
    scaled = {f"X{i + 1}": xs[i] / box[i] for i in range(n)}
    own = reg.get_model_string(reg.model_, 12)
    rows = []
    for member in reg.pareto_front_:
        string = reg.get_model_string(member["tree"], 12)
        try:
            F = sy * sp.sympify(string, locals=scaled)
            V = F - F.subs({s: 0 for s in xs}) - sum(sp.diff(F, s).subs({t: 0 for t in xs}) * s for s in xs)
            tree = E.to_tree(V, leaves)
            f = sp.lambdify(xs, F, "numpy")
            ft, fg, fx = (np.broadcast_to(f(*A.T), A.shape[:1]) for A in (Xt, G, X))
            vg = E.value(tree, G)
        except (E.NotWritable, TypeError, ValueError, ZeroDivisionError, RecursionError) as err:
            rows.append({"pyoperon": string, "refused": f"{type(err).__name__}: {err}"})
            continue
        rows.append({"pyoperon": string, "own_pick": string == own, "nodes": E.size(tree),
                     "r2_samples": E.r_squared(y, fx), "r2_fresh": E.r_squared(yt, ft),
                     "F_vs_kan_max_rel": float(np.max(np.abs(fg - yg) / yg)), "F_vs_kan_mean_rel": float(np.mean(np.abs(fg - yg) / yg)),
                     "V_vs_kan_max_rel": float(np.max(np.abs(vg - yg) / yg)), "V_vs_kan_mean_rel": float(np.mean(np.abs(vg - yg) / yg)),
                     "F_at_origin": float(F.subs({s: 0 for s in xs})), "V": str(V), "_tree": tree})

    good = [r for r in rows if "refused" not in r and np.isfinite(r["r2_fresh"])]
    picks = {}
    if good:
        picks["most accurate"] = max(good, key=lambda r: r["r2_fresh"])
        for level in (0.999, 0.99):
            at = [r for r in good if r["r2_fresh"] >= level]
            if at:
                picks[f"shortest with R2 >= {level}"] = min(at, key=lambda r: r["nodes"])
    from src.CPU import rule as gp_rule

    for label, r in picks.items():
        r.setdefault("picked_as", []).append(label)
        if "check" in r:
            continue
        constants = []
        expression = E.text(r["_tree"], constants)
        r["expression"], r["constants"] = expression, constants
        if r["nodes"] > E.MAX_NODES or len(constants) > E.MAX_CONSTANTS:
            r["check"] = {"refused": f"{r['nodes']} nodes, {len(constants)} constants"}
            continue
        try:
            o = gp_rule.fitness_fixed_constants(expression, np.asarray(constants, float), extra=0.0)
            c = o["check"] or {}
            r["check"] = {"rule": o["fitness"], "cv": c.get("cv"), "kappa": c.get("kappa"), "verified": o["numerically_verified"],
                          "volume": o["grid"]["sublevel_fraction"]}
        except ValueError as err:
            r["check"] = {"refused": str(err)}
    for r in rows:
        r.pop("_tree", None)
    rep = {"state": path, "box": box.tolist(), "n_samples": n_samples, "seed": seed, "symbols": symbols,
           "max_length": max_length, "max_depth": max_depth, "population": population, "generations": generations, "seconds": seconds,
           "front": rows}
    with open(os.path.join(out, f"distill_n{n_samples}_s{seed}.json"), "w") as handle:
        json.dump(rep, handle, indent=1)
    print(f"# N {n_samples} seed {seed}: {len(rows)} formulas on the front, {seconds:.0f} s")
    for label, r in picks.items():
        c = r["check"]
        verdict = c.get("refused") or f"c_v* {c['cv']} kappa* {c['kappa']} verified {c['verified']} rule {c['rule']}"
        print(f"  {label:28s}: {r['nodes']:4d} nodes, R2 samples {r['r2_samples']:.6f} fresh {r['r2_fresh']:.6f}, "
              f"V against the KAN max {r['V_vs_kan_max_rel']:.3e} mean {r['V_vs_kan_mean_rel']:.3e} | {verdict}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("example_dir"); ap.add_argument("path")
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out"); ap.add_argument("--symbols", default="add,sub,mul,aq,sin,exp,constant,variable")
    ap.add_argument("--max-length", type=int, default=100); ap.add_argument("--population", type=int, default=2000)
    ap.add_argument("--generations", type=int, default=200); ap.add_argument("--time-limit", type=int, default=1800)
    ap.add_argument("--max-depth", type=int, default=25)
    a = ap.parse_args()
    main(a.example_dir, a.path, a.n, a.seed, a.out, a.symbols, a.max_length, a.population, a.generations, a.time_limit, a.max_depth)
