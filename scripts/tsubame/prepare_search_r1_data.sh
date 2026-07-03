#!/bin/bash
#$ -cwd
#$ -N search_r1_data
#$ -l cpu_8=1
#$ -l h_rt=8:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_data.$JOB_ID.log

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
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export PYTHONNOUSERSITE=1

mkdir -p "$LOG_ROOT" "$DATA_ROOT/search_r1/retriever_index" "$DATA_ROOT/search_r1/training_data" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"

conda activate "$CONDA_ENVS_PATH/verltool"
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-}"
hostname
date

save_path="$DATA_ROOT/search_r1/retriever_index"

if [[ ! -f "$save_path/e5_Flat.index" || ! -f "$save_path/wiki-18.jsonl" ]]; then
  python ./verl/examples/sglang_multiturn/search_r1_like/local_dense_retriever/download.py --save_path "$save_path"

  if [[ ! -f "$save_path/e5_Flat.index" ]]; then
    cat "$save_path"/part_* > "$save_path/e5_Flat.index"
  fi

  if [[ -f "$save_path/wiki-18.jsonl.gz" && ! -f "$save_path/wiki-18.jsonl" ]]; then
    gzip -d "$save_path/wiki-18.jsonl.gz"
  fi
fi

test -f "$save_path/e5_Flat.index"
test -f "$save_path/wiki-18.jsonl"
ls -lh "$save_path"

if [[ ! -f "$DATA_ROOT/search_r1/training_data/train.parquet" || ! -f "$DATA_ROOT/search_r1/training_data/test.parquet" ]]; then
  python examples/data_preprocess/search_r1.py \
    --local_dir "$DATA_ROOT/search_r1/training_data" \
    --prefix_type search_r1
fi

python - <<'PY'
import os
import pandas as pd
root = os.environ["DATA_ROOT"]
for name in ["train.parquet", "test.parquet"]:
    path = os.path.join(root, "search_r1", "training_data", name)
    df = pd.read_parquet(path)
    print(path, df.shape, list(df.columns))
    print(df.head(1))
PY

date
