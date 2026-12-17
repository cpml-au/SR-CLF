# The steps of a KAN job, the same for every KAN example. A job script sources this file after it has set
#   EXAMPLE_DIR   the example folder, examples/<name>_kan
#   REPO_ROOT     the repository root
#   KAN_TASK      train (src/KAN/exact_train.py), distill (src/KAN/distill.py) or compare (tools/kan_compare.py)
# It needs Slurm and the packed Python environment $HOME/flex.tar.gz (FLEX_TAR names another file). Distillation
# also needs PyOperon: PYOPERON_VENV names a virtual environment that provides it, if the packed one does not.

set -eo pipefail
JOB="${SLURM_JOB_ID:-local}"

# 1. The Python environment, unpacked on the node (importing from the shared home is slow).
FLEX_TAR="${FLEX_TAR:-$HOME/flex.tar.gz}"
LOCAL_ENV="/tmp/flex_${JOB}"
mkdir -p "$LOCAL_ENV" && tar -xzf "$FLEX_TAR" -C "$LOCAL_ENV"
source "$LOCAL_ENV/bin/activate"
conda-unpack
if [ "$KAN_TASK" = distill ] && [ -n "${PYOPERON_VENV:-}" ]; then
    export PYTHONPATH="$(echo "$PYOPERON_VENV"/lib/python3*/site-packages)${PYTHONPATH:+:$PYTHONPATH}"
fi
cleanup() { status=$?; trap - EXIT INT TERM; rm -rf "$LOCAL_ENV" "/tmp/numba_kan_${JOB}"; exit "$status"; }
trap cleanup EXIT INT TERM

# 2. CPU only; one thread per process; the check's local searches on all cores of the job.
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export SYMCLF_KAN_SLSQP_WORKERS="$(( ${SLURM_CPUS_PER_TASK:-32} - 1 ))"
export SYMCLF_KAN_NUMBA_CACHE_DIR="/tmp/numba_kan_${JOB}"
export SYMCLF_RUNS_ROOT="$EXAMPLE_DIR/runs"
unset XLA_FLAGS

if [ "$KAN_TASK" = train ]; then
    # 3. A copy of the code in runs/<job>/code: the run imports only the copy, so editing the repository while it
    #    runs changes nothing in it. The settings come from config.yaml (src/KAN/settings.py).
    RUN_DIR="$EXAMPLE_DIR/runs/$JOB"; SNAP="$RUN_DIR/code"; NAME="$(basename "$EXAMPLE_DIR")"
    mkdir -p "$SNAP/src" "$SNAP/examples/$NAME"
    cp "$REPO_ROOT/src/__init__.py" "$SNAP/src/"
    rsync -a --exclude "__pycache__" "$REPO_ROOT/src/KAN" "$REPO_ROOT/src/CPU" "$SNAP/src/"
    rsync -a --exclude "__pycache__" --exclude "runs" "$EXAMPLE_DIR/" "$SNAP/examples/$NAME/"
    git -C "$REPO_ROOT" rev-parse HEAD > "$RUN_DIR/commit.txt" 2>/dev/null || true
    export PYTHONPATH="$SNAP/examples/$NAME:$SNAP${PYTHONPATH:+:$PYTHONPATH}"
    cd "$SNAP"
    python -u -m src.KAN.exact_train "$SNAP/examples/$NAME"
elif [ "$KAN_TASK" = compare ]; then
    # 3. The plots of the job's arguments (kan:<label>=<state>, expr:<label>=<json>; paths relative to runs/) against
    #    LQR, in runs/compare_<job>/.
    export PYTHONPATH="$EXAMPLE_DIR:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    cd "$EXAMPLE_DIR/runs"
    python -u "$REPO_ROOT/tools/kan_compare.py" "$EXAMPLE_DIR" "$EXAMPLE_DIR/runs/compare_$JOB" "$@"
else
    # 3. Distillation of a trained KAN: KAN_STATE (path under runs/), N_SAMPLES, SEEDS (default "0 1 2").
    export PYTHONPATH="$EXAMPLE_DIR:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    cd "$REPO_ROOT"
    for SEED in ${SEEDS:-0 1 2}; do
        python -u -m src.KAN.distill "$EXAMPLE_DIR" "$EXAMPLE_DIR/runs/$KAN_STATE" --n "$N_SAMPLES" --seed "$SEED"
    done
fi
