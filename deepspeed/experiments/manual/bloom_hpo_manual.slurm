#!/bin/bash
# ───────────────────────────── SLURM DIRECTIVES ─────────────────────────────
#SBATCH --job-name=bloom_hpo_serial_5_epochs   # Job name in queue
#SBACTH --reservation=distributedHPO
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1                             # Single node (all GPUs local)
#SBATCH --gpus-per-node=2                     # 2 × A100 GPUs
#SBATCH --cpus-per-task=6                     # 6 logical CPUs for the job
#SBATCH --time=03:00:00                       # Wall-clock limit (fits 12 runs × 5 epochs)
#SBATCH --constraint=a100                     # A100 (NGC 25.03 image has no V100 kernels)
#SBATCH --mem=128G                            # System RAM reservation


# ──────────────────────────── PATHS SETUP ─────────────────────────────
CURRENT_DIR=$(pwd)
cd "$CURRENT_DIR/../../"
export HF_HOME="/ibex/user/$USER/hf"
ROOT_DIR=$(pwd)
SCRIPT_DIR="$ROOT_DIR/scripts/manual"
CONFIG_DIR="$ROOT_DIR/config"
# ──────────────────────────── ENVIRONMENT SETUP ─────────────────────────────
#   Everything (CUDA, torch, DeepSpeed, MLflow) comes from the container image.
module load singularity
: "${SIF:=$ROOT_DIR/environment_less_CVEs.sif}"   # or: export SIF=/path/to.sif | docker://<repo>:<tag>
[[ "$SIF" == *://* || -f "$SIF" ]] || { echo "Container not found: $SIF (see deepspeed/README.md)"; exit 1; }
RUN="singularity exec --nv -B /ibex $SIF"


# export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file://$ROOT_DIR/mlruns}"
MLFLOW_SERVER_DIR="$( cd "$ROOT_DIR/mlflow" && pwd )"
# === MLflow wiring ===
# === Where mlflow-server writes the URI ===
PUBLISH_DIR="${PUBLISH_DIR:-$MLFLOW_SERVER_DIR/.mlflow}"   # adjust if server uses a different path
URI_FILE="$PUBLISH_DIR/current_uri.txt"

# Wait until the server has written the file
for i in {1..60}; do
  if [[ -f "$URI_FILE" ]]; then
    break
  fi
  echo "Waiting for MLflow URI in $URI_FILE ..."
  sleep 2
done

if [[ ! -f "$URI_FILE" ]]; then
  echo "ERROR: Could not find MLflow URI file ($URI_FILE)"
  exit 1
fi

export MLFLOW_TRACKING_URI="$(cat "$URI_FILE")"

echo "Using MLflow Tracking URI: $MLFLOW_TRACKING_URI"
export MLFLOW_ALLOW_FILE_STORE=true
# ───────────────────────────── HYPER-PARAM GRID ─────────────────────────────
#   Iterate over every combination of learning-rate (LR), batch-size (BS),
#   and weight-decay (WD). 3 × 2 × 2 = 12 serial fine-tune runs.
LRs=(1e-5 2e-4 5e-6)
BSs=(1 2)
WDs=(0.0 0.01)

# ────────────────────────────── TIME-STAMP LOGS ─────────────────────────────
# Record human-readable start time
printf '\n===== JOB %s START  : %(%F %T %Z)T =====\n' "$SLURM_JOB_ID" -1

# Always record finish time — fires on normal exit, error, or scancel
trap 'printf "\n===== JOB %s FINISH : %(%F %T %Z)T =====\n" "$SLURM_JOB_ID" -1' EXIT

# ────────────────────────── SERIAL GRID EXECUTION ───────────────────────────
# torchrun arguments:
#   --standalone           Run without distributed rendezvous server
#   --nproc_per_node=2     Launch 2 worker processes = 1 per GPU
for lr in "${LRs[@]}"; do
  for bs in "${BSs[@]}"; do
    for wd in "${WDs[@]}"; do
      echo "◆ Running combo: lr=$lr  bs=$bs  wd=$wd"
      $RUN torchrun --standalone --nproc_per_node=2 \
        "$SCRIPT_DIR/bloom_hpo_manual.py" \
          --lr "$lr" \
          --bs "$bs" \
          --wd "$wd" \
	  --deepspeed "$CONFIG_DIR/ds_config.json"
      echo "── combo finished ──"
    done
  done
done

# ──────────────────────────── LOGS PARSING ──────────────────────────────────

$RUN python3 "$SCRIPT_DIR/logs_parser.py" --logs "$CURRENT_DIR/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" --out "$CURRENT_DIR/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.csv"

# NOTE:
# • Each fine-tune run is completely independent; checkpoints go to
#   'checkpoints/' directory defined inside bloom_hpo_manual.py.
# • If you prefer parallel trials, switch to Ray Tune or separate SLURM array jobs.
