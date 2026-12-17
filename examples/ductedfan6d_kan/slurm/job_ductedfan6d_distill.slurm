#!/bin/bash -l
# Distillation of a trained KAN of examples/ductedfan6d_kan into one formula (src/KAN/distill.py), three seeds.
#     cd examples/ductedfan6d_kan/slurm && sbatch --export=ALL,KAN_STATE=<job>/<job>_champion.npz,N_SAMPLES=<N> job_ductedfan6d_distill.slurm
# Records: ../runs/<job>/distill/, Slurm logs: ../runs/.
#SBATCH --job-name=ductedfan6d_distill
#SBATCH --output=../runs/distill_%j.log
#SBATCH --error=../runs/distill_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=04:00:00

set -eo pipefail
_SCRIPT="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')"
SLURM_DIR="$(cd "$(dirname "${_SCRIPT:-${BASH_SOURCE[0]}}")" && pwd)"
EXAMPLE_DIR="$(cd "$SLURM_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXAMPLE_DIR/../.." && pwd)"
KAN_TASK=distill
source "$REPO_ROOT/tools/kan.sh"
