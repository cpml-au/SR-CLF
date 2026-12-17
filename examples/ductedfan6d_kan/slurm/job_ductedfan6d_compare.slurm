#!/bin/bash -l
# Plots of trained KANs of examples/ductedfan6d_kan against LQR (tools/kan_compare.py): region, closed-loop cost, V, Vdot,
# the KAN graphs.  State paths relative to ../runs/; the first kan: is the reference (the starts lie in its region).
#     cd examples/ductedfan6d_kan/slurm && sbatch job_ductedfan6d_compare.slurm "kan:<label>=<job>/<job>_champion.npz" [...]
# Output: ../runs/compare_<job>/, Slurm logs: ../runs/.
#SBATCH --job-name=ductedfan6d_compare
#SBATCH --output=../runs/compare_%j.log
#SBATCH --error=../runs/compare_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00

set -eo pipefail
_SCRIPT="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')"
SLURM_DIR="$(cd "$(dirname "${_SCRIPT:-${BASH_SOURCE[0]}}")" && pwd)"
EXAMPLE_DIR="$(cd "$SLURM_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXAMPLE_DIR/../.." && pwd)"
KAN_TASK=compare
source "$REPO_ROOT/tools/kan.sh"
