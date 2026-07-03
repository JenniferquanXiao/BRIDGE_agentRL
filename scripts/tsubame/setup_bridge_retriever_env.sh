#!/bin/bash
#$ -cwd
#$ -N bridge_ret_env
#$ -l gpu_1=1
#$ -l h_rt=3:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_retriever_env.$JOB_ID.log

set -euo pipefail

module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

export PROJECT_NAME=selective-agentRL
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export RETRIEVER_ENV="${RETRIEVER_ENV:-$BS_ROOT/envs/bridge-retriever-faissgpu18}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$BS_ROOT/conda-pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BS_ROOT/pip-cache}"
export RETRIEVER_RESET_ENV="${RETRIEVER_RESET_ENV:-0}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"

mkdir -p "$LOG_ROOT/env" "$BS_ROOT/envs" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
nvidia-smi
echo "RETRIEVER_ENV=$RETRIEVER_ENV"
echo "RETRIEVER_RESET_ENV=$RETRIEVER_RESET_ENV"
echo "CONDA_PKGS_DIRS=$CONDA_PKGS_DIRS"
echo "PIP_CACHE_DIR=$PIP_CACHE_DIR"

if [[ "$RETRIEVER_RESET_ENV" == "1" && -d "$RETRIEVER_ENV" ]]; then
  case "$RETRIEVER_ENV" in
    "$BS_ROOT"/envs/bridge-retriever-faissgpu*)
      echo "Resetting retriever env: $RETRIEVER_ENV"
      rm -rf "$RETRIEVER_ENV"
      ;;
    *)
      echo "Refusing to reset unexpected RETRIEVER_ENV=$RETRIEVER_ENV" >&2
      exit 1
      ;;
  esac
fi

if [[ ! -x "$RETRIEVER_ENV/bin/python" ]]; then
  conda create -y -p "$RETRIEVER_ENV" \
    -c pytorch -c nvidia -c conda-forge \
    python=3.10 faiss-gpu=1.8.0
else
  echo "Retriever env already exists; reusing it."
fi

"$RETRIEVER_ENV/bin/python" -m pip install --upgrade pip
"$RETRIEVER_ENV/bin/python" -m pip install --upgrade \
  --index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.8.0"
"$RETRIEVER_ENV/bin/python" -m pip install --upgrade \
  "accelerate" \
  "datasets==5.0.0" \
  "fastapi" \
  "huggingface_hub" \
  "peft==0.19.1" \
  "pydantic" \
  "safetensors" \
  "sentencepiece" \
  "transformers==4.57.6" \
  "uvicorn"

"$RETRIEVER_ENV/bin/python" - <<'PY'
import faiss
import numpy as np
import torch
import transformers
import datasets
import peft

print("faiss", getattr(faiss, "__version__", "unknown"), "gpus", faiss.get_num_gpus())
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("peft", peft.__version__)
if faiss.get_num_gpus() < 1:
    raise SystemExit("faiss.get_num_gpus() < 1")
dim = 16
xb = np.random.RandomState(0).randn(128, dim).astype("float32")
index = faiss.IndexFlatIP(dim)
index.add(xb)
co = faiss.GpuMultipleClonerOptions()
co.useFloat16 = True
co.shard = True
gpu_index = faiss.index_cpu_to_all_gpus(index, co=co)
scores, idxs = gpu_index.search(xb[:2], 3)
print("gpu_search_scores_shape", scores.shape)
print("gpu_search_first_idxs", idxs[0].tolist())
PY

"$RETRIEVER_ENV/bin/python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_bridge_retriever.${JOB_ID:-manual}.txt"
conda list -p "$RETRIEVER_ENV" > "$LOG_ROOT/env/conda_list_bridge_retriever.${JOB_ID:-manual}.txt"
echo "bridge retriever env setup passed"
