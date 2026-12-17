# SR-CLF, CPU pipeline

Symbolic regression of control Lyapunov functions (CLFs). For a system

    x' = f(x) + G(x) u

the code searches for a formula V(x) by genetic programming, checks every candidate numerically, and tunes
the constants of the formula with CMA-ES. Everything runs on CPUs.

## What is where

| Path | What it is |
|---|---|
| `examples/<name>/systems/<name>.py` | the system: f, G, the state box (sympy). The one file you write for a new system. |
| `examples/<name>/config.yaml` | every numerical setting of a run, and at the bottom the GP settings (`gp:` block). |
| `examples/<name>/slurm/job_<name>_cpu.slurm` | the job script, 24 lines: cluster settings only (partition, nodes, time). |
| `examples/<name>/runs/<job>/` | what a run writes (not in git). |
| `examples/<name>/reference/<job>/` | settings and records of the reference jobs, kept for comparison. |
| `src/CPU/run.py` | the runner, the same for every example: `python -m src.CPU.run examples/<name>`. |
| `src/CPU/gp_engine.py` | what happens to each tree: grid stage, check, CMA. |
| `src/CPU/lattice.py`, `deterministic_search.py`, `rule.py` | the grid stage, the check (c_v*, kappa*), the fitness rule. |
| `src/CPU/encode.py`, `evalnb.py` | turn a tree into numbers: V, its gradient, a, b at many points. |
| `src/cma_all.py` | which trees get how many CMA evaluations: options (b) and (c). |
| `src/settings.py`, `src/CPU/config.py` | read `config.yaml` (see `docs/SETTINGS_CPU.md`). |
| `tools/cluster.sh` | the steps of every job: Python environment, settings, Ray on all nodes, the run. |
| `tools/submit_frozen.sh` | submits a job from a fixed copy of the committed code. |
| `tests/gates/` | two unit tests of the CMA budgets. |
| `docs/MAP.md` | where the files of the earlier SymCLF repository are now. |
| `docs/SETTINGS_CPU.md` | every setting: key in `config.yaml`, environment variable, meaning. |

## What a run does

1. The job (`tools/cluster.sh`, the same for every example) unpacks the Python environment on every node,
   reads `config.yaml`, starts Ray on all nodes and starts the runner.
2. The runner builds the trees' building blocks from the `gp:` block: the states x1..xn, the listed
   primitives, and one constant symbol `a` (each `a` in a tree is its own constant). flex evolves the trees on
   several islands.
3. Every tree goes through these stages (`src/CPU/gp_engine.py`):
   - **gate**: a tree with `stages.gate.max_length` nodes or more gets fitness 1e8.
   - **grid stage** (`lattice.py`): V on a grid of `grid.points_per_axis` points per state. A tree that does
     not contain every state, or whose V is not finite, is "dead": it keeps a large score and is not checked.
   - **check** (`deterministic_search.py`): the two margins below, by a scan of many points followed by local
     searches from the worst points.
   - **fitness** (`rule.py`).
4. CMA-ES tunes the constants of the live trees, with the same fitness as objective (`stages.tune.mode`):
   - `cma_all`, option (b): every live structure, more evaluations for the better ranked ones.
   - `cma_vip`, option (c): the seed template first, then a random draw from the best, then the rest.
5. After each generation the best tree is appended to `runs/<job>/<job>_best_per_generation.jsonl`, and every
   numerically verified (expression, constants) pair to `runs/<job>/<job>_numerically_verified.csv`.

### The two margins and the fitness

With W = V - V(0), a = grad V . f, b = grad V . G, and the input bound rho (`verification.u_max`):

    c_v*   = min over the box, x != 0, of  min( W / |x|^2 ,  x . grad V / (2 |x|^2) )
    kappa* = - max over the points with W > 0 of  (a - rho * sum_k |b_k|) / W

A candidate is **numerically verified** when c_v* > `verification.pd_eps` and kappa* > `verification.kappa_min`.
This is the result of a search: no violation was found. It is not a proof.

    fitness = grid score + check cost + complexity penalty

For a live tree this is the rule of `src/CPU/rule.py` on c_v* and kappa* (a region term and three hinges:
`fitness.hinge.*`), plus `fitness.length_reg` per node and `fitness.nested_penalty` per nested call.
Lower is better.

## Running

On a Slurm cluster, from the repository root:

    tools/submit_frozen.sh <name> job_<name>_cpu.slurm -p <partition> --nodes=<N> --cpus-per-task=<C> --mem=<M> --time=<T>

The options after the script name are ordinary `sbatch` options and replace the `#SBATCH` lines of the job
script. The run uses one worker per core (two cores are kept for the driver). Without the helper: `cd examples/<name>/slurm && sbatch job_<name>_cpu.slurm`.

Change a setting for one job without editing a file:

    ... --export=ALL,SYMCLF_TUNE_MODE=cma_vip,SYMCLF_OPT_GENERATIONS=50

## Common tasks

| Task | What to edit |
|---|---|
| Add a system | Copy an example folder. In `systems/<name>.py` set `NAME`, `N_STATES`, `N_INPUTS`, `BOX_HALF_WIDTHS`, `fSR`, `GSR`, `Q_MATRIX`, `R_MATRIX`. In `config.yaml` set `system.name`, `system.box`, `grid.points_per_axis`, `verification.u_max`, `verification.lattice`. Rename the job script. |
| Change a weight or a target of the fitness | `fitness.*` in `config.yaml` (for example `fitness.hinge.kappa_target`). |
| Switch the constant tuning | `stages.tune.mode`: `cma_all` or `cma_vip`; budgets in `stages.cma_all` and `stages.cma_vip`. |
| Change the GP (population, islands, generations, primitives) | the `gp:` block at the bottom of `config.yaml`. |
| More or fewer cores | the `sbatch` options (`--nodes`, `--cpus-per-task`). Nothing else changes. |

## Reference jobs and reproduction

`examples/<name>/reference/<job>/` holds the records of 13 reference jobs: the best tree of every
generation (`<job>_best_per_generation.jsonl`) and every numerically verified (formula, constants) pair
(`<job>_numerically_verified.csv`).

Each example's `config.yaml` gives the settings of its reference job, with three exceptions. Two examples
have a second reference job that took a few settings on the `sbatch` line, and the cartpole4d file was
changed afterwards:

| Example | `config.yaml` describes | The other job, with these settings on the `sbatch` line |
|---|---|---|
| ex2d1 | 148600 (the file also sets `verification.kappa_norm: w`, the code's default) | 148609: `SYMCLF_CHECK_KAPPA_NORM=xqx,SYMCLF_CHECK_PEN_CV_TARGET=1.0,SYMCLF_CHECK_PEN_KAPPA_TARGET=7019.0423484208995,SYMCLF_CHECK_PEN_VOL_TARGET=0.7406305770374777` |
| vanderpol2 | 148603 | 148619: `SYMCLF_OPT_GENERATIONS=200,SYMCLF_CHECK_PEN_CV_TARGET=1.682132389935447,SYMCLF_CHECK_PEN_KAPPA_TARGET=1.0,SYMCLF_CHECK_PEN_VOL_TARGET=0.7406305770374777` |
| cartpole4d | 200 generations and the `exp` primitive switched on | 148669 ran with `generations: 20000`, without `exp`, and `SYMCLF_TUNE_MODE=cma_vip` |

- **Evaluating a given formula is reproducible.** Recomputing every record of the 13 jobs with this code gave
  the stored fitness, c_v* and kappa* digit for digit: 1,457 generation records and 68,521 verified pairs,
  0 differing, on the CPU types the jobs ran on. On another CPU type the last digits can differ.
- **A new run does not grow the same trees.** The random numbers of the genetic programming are not seeded.
  What a new run does repeat is the CMA search on the seed template in option (c): the same path and the
  same result (measured to about 11 digits on another CPU type).

The tag `exact-copy` marks the state that was checked this way.

## KAN route: a trained network, then one formula

The same check and the same rule can price a Kolmogorov-Arnold network (KAN) instead of a tree. `src/KAN`
trains a KAN as a control Lyapunov function and then distills it into one closed-form formula, which the GP
pipeline's own check verifies. Two examples: `examples/cartpole4d_kan` (4 states, 1 input) and
`examples/ductedfan6d_kan` (6 states, 2 inputs).

| Path | What it is |
|---|---|
| `examples/<name>_kan/config.yaml` | every setting of the training; the values of the reported run of the example. |
| `examples/<name>_kan/slurm/job_<name>_kan.slurm`, `job_<name>_distill.slurm` | the job scripts: cluster settings only; the steps are in `tools/kan.sh`. |
| `src/KAN/exact_train.py` | the training: `python -m src.KAN.exact_train examples/<name>_kan`. |
| `src/KAN/kan_model.py`, `evalkan.py`, `encode.py` | the KAN: its state, and V, grad V, a, b at many points (numba) for the check. |
| `src/KAN/jax_kan.py` | the same KAN in JAX, for the derivative of the loss with respect to the KAN's parameters. |
| `src/KAN/deterministic_search.py`, `lattice.py`, `bind.py`, `rule.py` | the check and the rule for a KAN: the published `src/CPU` check run with the KAN's evaluator (`bind.py`), no copy. |
| `src/KAN/parameters.py` | the search coordinates z and the KAN's parameters, theta = theta0 + T z. |
| `src/KAN/distill.py`, `tree.py` | the distillation into one formula and the formula trees it writes. |
| `src/KAN/config.py`, `settings.py`, `util.py` | settings (config.yaml -> environment variables) and small helpers. |
| `tools/kan_compare.py`, `examples/<name>_kan/slurm/job_<name>_compare.slurm` | plots of trained KANs against LQR: region of attraction, closed-loop cost, V, Vdot, the KAN graph. |

### What a training run does

1. It starts from V = x1^2 + ... + xn^2, written as a KAN of width [n, 8, 1] (cubic B-spline edges), with
   V(x) = KAN(x) - KAN(0) - grad KAN(0).x, so V(0) = 0 and grad V(0) = 0.
2. One step:
   - the check prices the KAN and returns c_v*, kappa*, the grid numbers and the worst points it found;
   - the loss is the rule on these numbers, plus, once the KAN is verified, a cost term: weight x
     clip(1 - target / H, 0, 1), H = mean |HJB residual| / |x|^2 of the best multiple of V;
   - its derivative is taken at the check's worst points only (envelope theorem). Where a component b_k of
     grad V . G is 0 at the worst point, a Lagrange multiplier of the surface b_k = 0 gives the slope;
   - L-BFGS proposes a step and a weak Wolfe line search accepts it; every trial is priced by the full check
     (a lower bound can rule a trial out without a check). When the line search fails, a proximal bundle step
     combines the slopes found nearby. A verified KAN short of the c_v* target may be rescaled, V -> sV.
3. The run stops at loss 0 (every target of the rule met), when no descent is left, or at `kan.max_hours`.

Records in `runs/<job>/`: `<job>_steps.jsonl` (one line per step: loss, check numbers, worst points),
`<job>_numerically_verified.csv`, `<job>_champion.npz` (the best KAN), `states/step_<k>.npz`, `<job>_summary.json`.

### Distillation

    sbatch --export=ALL,KAN_STATE=<job>/<job>_champion.npz,N_SAMPLES=<N> job_<name>_distill.slurm

samples V of the KAN at N points of the box, fits one formula to (x, V) with PyOperon (only the functions the
GP can write: +, -, x, sin, exp, aq(p, q) = p / sqrt(1 + q^2)), writes it as F(x) - F(0) - grad F(0).x and runs
the GP pipeline's check (`src/CPU/rule.py`) on the most accurate formula of each fit. The result,
`runs/<job>/distill/distill_n<N>_s<seed>.json`, holds every formula of PyOperon's front with its accuracy on
200,000 fresh points; the one marked "most accurate" also holds `expression` and `constants` in the GP's
syntax and its check numbers.

### Running

    cd examples/<name>_kan/slurm && mkdir -p ../runs && sbatch -p <partition> job_<name>_kan.slurm

One node, 32 cores, CPU only. Training is reproducible: the same code, settings, CPU type and number of cores
give the same steps digit for digit. A different CPU type or core count gives the same quality by a different
path (the numbers agree to about 11 digits at the first step).

## Requirements

- Python packages: `environment.yml` or `requirements.txt`. The run also imports `jax` and, through flex,
  `scikit-learn`.
- The KAN distillation also needs PyOperon (`pyoperon` 0.6.1). If the packed environment does not provide it,
  `PYOPERON_VENV` names a virtual environment that does (`tools/kan.sh`).
- flex at commit `4f5746e` with the patch in `docs/flex_patch/`, and the deap fork flex uses
  (`github.com/cpml-au/deap`).
- Slurm with `srun`. The job script expects the packed Python environment at `$HOME/flex.tar.gz`
  (`FLEX_TAR` names another path).
