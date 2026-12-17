# ductedfan6d_kan

The planar ducted fan of `systems/ductedfan6d.py` (6 states, 2 inputs; f, G, the box, Q and R) with a
Kolmogorov-Arnold network (KAN) as the candidate control Lyapunov function. `config.yaml` holds every setting.
The method is described in the top-level README ("KAN route").

## Running

Training (one node, 32 cores, CPU only):

    cd examples/ductedfan6d_kan/slurm && mkdir -p ../runs && sbatch -p <partition> job_ductedfan6d_kan.slurm

Distillation of a trained KAN into one formula (three seeds; 500 samples or more for this system):

    sbatch -p <partition> --export=ALL,KAN_STATE=<job>/<job>_champion.npz,N_SAMPLES=5000 job_ductedfan6d_distill.slurm

Plots of trained KANs against LQR (region, closed-loop cost, V, Vdot, the KAN graph; output in `runs/compare_<job>/`):

    sbatch -p <partition> job_ductedfan6d_compare.slurm "kan:<label>=<job>/<job>_champion.npz"

## Reported result

On a node with AMD EPYC 9535 processors, 32 cores:

| | |
|---|---|
| KAN | width [6, 8, 1], cubic B-splines on 6 intervals, 552 parameters, start V = x'x |
| numerically verified | at step 14 (2 min) |
| end | step 368, no descent left (27 min): rule 27.48 |
| c_v*, kappa* | 0.0119, 1.000 |

The rule is short of 0 mainly through the volume target (the certified sublevel set is a small part of the box)
and the c_v* target. On another CPU type the run takes a different path to a result of the same quality: an
earlier run on another node type ended at rule 26.90 (c_v* 0.0148, kappa* 1.000).
