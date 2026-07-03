#!/bin/bash
#$ -cwd
#$ -N verltool_setup
#$ -l cpu_8=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/verltool_setup.$JOB_ID.log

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
export OUT_ROOT=$BS_ROOT/outputs
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export PIP_CACHE_DIR=$JOB_TMP/pip-cache
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export UV_LINK_MODE=copy

mkdir -p "$LOG_ROOT" "$OUT_ROOT" "$DATA_ROOT" "$CKPT_ROOT" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$WORK/pip-cache" "$PIP_CACHE_DIR" \
  "$LOG_ROOT/env"

cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
echo "REPO_ROOT=$REPO_ROOT"
git rev-parse HEAD 2>/dev/null || sed -n '1p' exp_logs/search_r1_repro/REPRO_VERSION.txt

if [[ ! -x "$CONDA_ENVS_PATH/verltool/bin/python" ]]; then
  conda create -y -p "$CONDA_ENVS_PATH/verltool" python=3.10
fi

conda activate "$CONDA_ENVS_PATH/verltool"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e verl
python -m pip install -e ".[vllm,acecoder,torl,search_tool]"
python -m pip install 'ray==2.55.1' 'numpy<2.0.0' 'transformers>=4.55.2,<5'
python -m pip install "flash-attn==2.8.3" --no-build-isolation

python - <<'PY'
import torch, transformers, ray, vllm, verl, verl_tool
from transformers import AutoModelForVision2Seq
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__, "AutoModelForVision2Seq", AutoModelForVision2Seq)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
print("verl", getattr(verl, "__version__", "unknown"))
print("verl_tool import ok")
PY

python -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool.$JOB_ID.txt"

conda deactivate

if [[ ! -x "$CONDA_ENVS_PATH/search-retriever/bin/python" ]]; then
  conda create -y -p "$CONDA_ENVS_PATH/search-retriever" python=3.10
fi

conda install -y -p "$CONDA_ENVS_PATH/search-retriever" -c pytorch -c nvidia faiss-gpu=1.8.0
"$CONDA_ENVS_PATH/search-retriever/bin/python" -m pip install --upgrade pip
"$CONDA_ENVS_PATH/search-retriever/bin/python" -m pip install transformers datasets fastapi numpy torch uvicorn
"$CONDA_ENVS_PATH/search-retriever/bin/python" - <<'PY'
import faiss, torch, transformers, datasets, fastapi, uvicorn
print("faiss", faiss.__version__, "gpus", faiss.get_num_gpus())
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
PY

"$CONDA_ENVS_PATH/search-retriever/bin/python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_search_retriever.$JOB_ID.txt"
conda list -p "$CONDA_ENVS_PATH/search-retriever" > "$LOG_ROOT/env/conda_list_search_retriever.$JOB_ID.txt"

date
