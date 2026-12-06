#!/bin/bash
#SBATCH --job-name=bayesian_head
#SBATCH --output=logs/%x-%j.out
#SBATCH --ntasks=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

# ----------- dynamic HPO ranges from env vars or defaults ---------------------
: "${LR_LOWER:=5e-6}"
: "${LR_UPPER:=2e-4}"
: "${BS_CHOICES:=1 2}"
: "${WD_CHOICES:=0.0 0.01}"


CURRENT_DIR=$(pwd)
WORKER_DIR=$CURRENT_DIR


ROOT_DIR="$( cd "$CURRENT_DIR/../../../../" && pwd )"
SCRIPT_DIR="$ROOT_DIR/scripts/raytune/scheduler/bayesian"
DS_CONFIG_DIR="$ROOt_DIR/config"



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


# ---------- container + MLflow -----------------------------------------------
module load singularity
: "${SIF:=$ROOT_DIR/hpo-raytune-mlflow.sif}"   # or: export SIF=/path/to.sif | docker://<repo>:<tag>
[[ "$SIF" == *://* || -f "$SIF" ]] || { echo "Container not found: $SIF (see deepspeed/README.md)"; exit 1; }
export SIF                                      # inherited by the worker jobs (sbatch exports env)
RUN="singularity exec --nv -B /ibex $SIF"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file://$ROOT_DIR/mlruns}"

# ---------- worker count ------------------------------------------------------
: "${NUM_WORKERS:=1}"     # export NUM_WORKERS before sbatch to change

# ---------- dynamic ports ----------------------------------------------------
export server_port=$($RUN python3 - <<'PY'
import socket
s = socket.socket()
s.bind(('', 0))
print(s.getsockname()[1])
s.close()
PY
)
export dashboard_port=$($RUN python3 - <<'PY'
import socket
s = socket.socket()
s.bind(('', 0))
print(s.getsockname()[1])
s.close()
PY
)

export node=$(/bin/hostname -s)

# ---------- scratch dirs -----------------------------------------------------

export redis_password=${SLURM_JOBID}
export head_node_ip=$(hostname -I | awk '{print $2}')
export ip_head=${head_node_ip}:${server_port}
echo "${ip_head} ${redis_password} ${dashboard_port}" > head_node_info

# ---------- start Ray head ----------------------------------------------------
$RUN ray start --node-ip-address ${head_node_ip} --port ${server_port} \
          --redis-password=${redis_password} --head \
          --dashboard-port ${dashboard_port} --dashboard-host=127.0.0.1 \
          --num-cpus $SLURM_CPUS_PER_TASK  --num-gpus 0 --block &

sleep 20

# ---------- spawn workers -----------------------------------------------------
job_ids=()
for (( i=1; i<=${NUM_WORKERS}; i++ )); do
  job_ids[$i]=$(sbatch -x $SLURM_NODELIST "$WORKER_DIR/worker_node_raytune_bayesian_hpo.slurm" | awk '{print $4}')
done

# wait until workers leave PD (pending) state
job_ids_str=$(IFS=,; echo "${job_ids[*]}")
while squeue -j "$job_ids_str" -t PD -h | grep -q . ; do
| grep -q . ; do
  echo "Waiting for worker(s) to start"; sleep 20
done

# Define a cleanup function to cancel workers
cleanup() {
  echo "Head job exiting. Cancelling worker jobs..."
  for id in "${job_ids[@]}"; do
    if [[ -n "$id" ]]; then
      scancel "$id"
    fi
  done
}
# Run cleanup on both success and failure
trap cleanup EXIT

# ---------- run the Tune driver ----------------------------------------------
export ip_head
export head_node_ip
export redis_password
echo "Launching script from: $(pwd)"
$RUN python3 -u "$SCRIPT_DIR/raytune_bayesian_hpo.py" \
	--num_train_epochs 5 \
	--deepspeed $ROOT_DIR/config/ds_config.json \
	--lr_lower $LR_LOWER \
	--lr_upper $LR_UPPER\
  --per_device_bs_choices $BS_CHOICES \
	--wd_choices $WD_CHOICES

# ---------- shutdown ----------------------------------------------------------
touch shutdown.txt
sleep 20
$RUN ray stop
rm shutdown.txt
