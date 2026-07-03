#!/bin/bash
#$ -cwd
#$ -N bridge_env
#$ -l gpu_1=1
#$ -l h_rt=0:30:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_env_check.$JOB_ID.log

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
export DATA_ROOT=$BS_ROOT/data
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export CONDA_ENVS_PATH=$WORK/conda/envs
export BRIDGE_VENVS_PATH="${BRIDGE_VENVS_PATH:-$WORK/venvs}"
export BRIDGE_VERLTOOL_ENV="${BRIDGE_VERLTOOL_ENV:-$BRIDGE_VENVS_PATH/verltool-bridge}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$LOG_ROOT/bridge_search_r1" "$LOG_ROOT/env"
cd "$REPO_ROOT"

hostname
date
nvidia-smi
if [[ ! -x "$BRIDGE_VERLTOOL_ENV/bin/python" ]]; then
  echo "Missing BRIDGE_VERLTOOL_ENV python: $BRIDGE_VERLTOOL_ENV/bin/python" >&2
  echo "Run scripts/tsubame/setup_bridge_verltool_env.sh before BRIDGE env check." >&2
  exit 1
fi
bash -n \
  verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh

test -f "$DATA_ROOT/search_r1/retriever_index/e5_Flat.index"
test -f "$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl"
test -f "$DATA_ROOT/search_r1/training_data/train.parquet"
test -f "$DATA_ROOT/search_r1/training_data/test.parquet"

"$BRIDGE_VERLTOOL_ENV/bin/python" - <<'PY'
import datasets, faiss, peft, ray, torch, transformers, uvicorn, vllm, verl_tool
from fastapi import FastAPI

print("datasets", datasets.__version__)
print("faiss", getattr(faiss, "__version__", "unknown"), "gpus", faiss.get_num_gpus())
print("peft", peft.__version__)
print("ray", ray.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("uvicorn", uvicorn.__version__, FastAPI)
print("vllm", vllm.__version__)
print("verl_tool import ok")
PY

"$BRIDGE_VERLTOOL_ENV/bin/python" -m py_compile \
  verl_tool/bilevel_rag/retrieval/server.py \
  verl_tool/bilevel_rag/tool_server/server.py \
  verl_tool/bilevel_rag/tool_server/search_retrieval.py \
  verl_tool/bilevel_rag/trainer/main_ppo.py \
  verl_tool/bilevel_rag/trainer/ray_trainer.py \
  verl_tool/bilevel_rag/eta/updater.py \
  verl_tool/bilevel_rag/eta/query_encoder.py

"$BRIDGE_VERLTOOL_ENV/bin/python" -m pip freeze \
  > "$LOG_ROOT/env/pip_freeze_verltool.bridge_env.${JOB_ID:-manual}.txt"

echo "bridge env check passed"
