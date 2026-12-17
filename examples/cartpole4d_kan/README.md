# cartpole4d_kan

The cart-pole of `systems/cartpole4d.py` (4 states, 1 input; f, G, the box, Q and R) with a Kolmogorov-Arnold
network (KAN) as the candidate control Lyapunov function. `config.yaml` holds every setting; its values are those
of the reported run below. The method is described in the top-level README ("KAN route").

## Running

Training (one node, 32 cores, CPU only):

    cd examples/cartpole4d_kan/slurm && mkdir -p ../runs && sbatch -p <partition> job_cartpole4d_kan.slurm

Distillation of a trained KAN into one formula (three seeds):

    sbatch -p <partition> --export=ALL,KAN_STATE=<job>/<job>_champion.npz,N_SAMPLES=50 job_cartpole4d_distill.slurm

Plots of trained KANs against LQR (region, closed-loop cost, V, Vdot, the KAN graph; output in `runs/compare_<job>/`):

    sbatch -p <partition> job_cartpole4d_compare.slurm "kan:<label>=<job>/<job>_champion.npz"

## Reported result

Training on a node with AMD EPYC 9535 processors, 32 cores:

| | |
|---|---|
| KAN | width [4, 8, 1], cubic B-splines on 6 intervals, 392 parameters, start V = x'x |
| numerically verified | at step 37 (4 min on 32 cores) |
| end | step 97: loss 0, every target of the rule met (8 min) |
| c_v*, kappa* | 0.0500, 1.0131 |
| distillation, 50 samples, seed 0 | a 111-node formula with sin / exp / aq terms; numerically verified, c_v* 0.0489, kappa* 0.989; mean relative difference to the KAN on 200,000 fresh points 0.11 % |

The training is reproducible: the same code, settings, CPU type and number of cores give the same steps digit for
digit.
