#!/bin/bash
#$ -cwd
#$ -N bridge_env_setup
#$ -l gpu_1=1
#$ -l h_rt=2:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_env_setup.$JOB_ID.log

set -euo pipefail

module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$WORK/conda/envs}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$WORK/conda/pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WORK/pip-cache}"
export BASE_VERLTOOL_ENV="${BASE_VERLTOOL_ENV:-$CONDA_ENVS_PATH/verltool}"
export BRIDGE_ENV_MODE="${BRIDGE_ENV_MODE:-venv-overlay}"
export BRIDGE_VENVS_PATH="${BRIDGE_VENVS_PATH:-$WORK/venvs}"
export BRIDGE_VERLTOOL_ENV="${BRIDGE_VERLTOOL_ENV:-$BRIDGE_VENVS_PATH/verltool-bridge}"
export BRIDGE_FAISS_FLAVOR="${BRIDGE_FAISS_FLAVOR:-cpu}"
export BRIDGE_RESET_ENV="${BRIDGE_RESET_ENV:-0}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$LOG_ROOT/env" "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$BRIDGE_VENVS_PATH"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
nvidia-smi
echo "BASE_VERLTOOL_ENV=$BASE_VERLTOOL_ENV"
echo "BRIDGE_ENV_MODE=$BRIDGE_ENV_MODE"
echo "BRIDGE_VERLTOOL_ENV=$BRIDGE_VERLTOOL_ENV"
echo "BRIDGE_FAISS_FLAVOR=$BRIDGE_FAISS_FLAVOR"
echo "BRIDGE_RESET_ENV=$BRIDGE_RESET_ENV"

if [[ ! -x "$BASE_VERLTOOL_ENV/bin/python" ]]; then
  echo "Missing base verltool env: $BASE_VERLTOOL_ENV" >&2
  exit 1
fi

if [[ "$BRIDGE_RESET_ENV" == "1" && -d "$BRIDGE_VERLTOOL_ENV" ]]; then
  case "$BRIDGE_VERLTOOL_ENV" in
    "$CONDA_ENVS_PATH"/verltool-bridge*|"$BRIDGE_VENVS_PATH"/verltool-bridge*)
      echo "Resetting existing BRIDGE env: $BRIDGE_VERLTOOL_ENV"
      rm -rf "$BRIDGE_VERLTOOL_ENV"
      ;;
    *)
      echo "Refusing to reset unexpected BRIDGE_VERLTOOL_ENV=$BRIDGE_VERLTOOL_ENV" >&2
      exit 1
      ;;
  esac
fi

stale_conda_bridge_env="$CONDA_ENVS_PATH/verltool-bridge"
if [[ "$BRIDGE_RESET_ENV" == "1" && "$BRIDGE_ENV_MODE" == "venv-overlay" && "$BRIDGE_VERLTOOL_ENV" != "$stale_conda_bridge_env" && -d "$stale_conda_bridge_env" ]]; then
  echo "Removing stale failed conda clone: $stale_conda_bridge_env"
  rm -rf "$stale_conda_bridge_env"
fi

if [[ ! -x "$BRIDGE_VERLTOOL_ENV/bin/python" ]]; then
  case "$BRIDGE_ENV_MODE" in
    venv-overlay)
      echo "Creating lightweight venv overlay with base env site-packages..."
      "$BASE_VERLTOOL_ENV/bin/python" -m venv --system-site-packages "$BRIDGE_VERLTOOL_ENV"
      ;;
    conda-clone)
      echo "Cloning base env to BRIDGE env..."
      conda create -y -p "$BRIDGE_VERLTOOL_ENV" --clone "$BASE_VERLTOOL_ENV"
      ;;
    *)
      echo "Unknown BRIDGE_ENV_MODE=$BRIDGE_ENV_MODE; expected venv-overlay or conda-clone" >&2
      exit 1
      ;;
  esac
else
  echo "BRIDGE env already exists; reusing it."
fi

case "$BRIDGE_FAISS_FLAVOR" in
  cpu)
    echo "Installing CPU FAISS wheel for BRIDGE gpu_1 smoke..."
    "$BRIDGE_VERLTOOL_ENV/bin/python" -m pip install --upgrade "faiss-cpu==1.14.3"
    ;;
  gpu-official)
    echo "Installing GPU FAISS using current upstream FAISS conda channel set..."
    conda install -y -p "$BRIDGE_VERLTOOL_ENV" -c pytorch -c nvidia -c conda-forge faiss-gpu=1.14.3
    ;;
  gpu-search-r1)
    echo "Installing GPU FAISS using the Search-R1 README-era conda route..."
    conda install -y -p "$BRIDGE_VERLTOOL_ENV" -c pytorch -c nvidia faiss-gpu=1.8.0
    ;;
  *)
    echo "Unknown BRIDGE_FAISS_FLAVOR=$BRIDGE_FAISS_FLAVOR; expected cpu, gpu-official, or gpu-search-r1" >&2
    exit 1
    ;;
esac

"$BRIDGE_VERLTOOL_ENV/bin/python" - <<'PY'
import datasets, faiss, peft, torch, transformers

print("datasets", datasets.__version__)
print("faiss", getattr(faiss, "__version__", "unknown"))
print("faiss_gpus", faiss.get_num_gpus())
print("peft", peft.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
PY

"$BRIDGE_VERLTOOL_ENV/bin/python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool_bridge.${JOB_ID:-manual}.txt"
if [[ -d "$BRIDGE_VERLTOOL_ENV/conda-meta" ]]; then
  conda list -p "$BRIDGE_VERLTOOL_ENV" > "$LOG_ROOT/env/conda_list_verltool_bridge.${JOB_ID:-manual}.txt"
fi

echo "bridge verltool env setup passed"
