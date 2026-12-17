#!/bin/bash -l
# Training of a KAN as a control Lyapunov function for examples/ductedfan6d_kan, on CPUs. This file holds the
# cluster settings only (the #SBATCH lines); the settings of the training are in ../config.yaml and the steps of
# the job in tools/kan.sh.
#     cd examples/ductedfan6d_kan/slurm && mkdir -p ../runs && sbatch job_ductedfan6d_kan.slurm
# Records: ../runs/<job>/, Slurm logs: ../runs/.
#SBATCH --job-name=ductedfan6d_kan
#SBATCH --output=../runs/output_%j.log
#SBATCH --error=../runs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=48:00:00

set -eo pipefail
_SCRIPT="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')"
SLURM_DIR="$(cd "$(dirname "${_SCRIPT:-${BASH_SOURCE[0]}}")" && pwd)"
EXAMPLE_DIR="$(cd "$SLURM_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXAMPLE_DIR/../.." && pwd)"
KAN_TASK=train
source "$REPO_ROOT/tools/kan.sh"
