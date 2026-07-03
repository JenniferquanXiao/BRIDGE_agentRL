#!/bin/bash
#$ -cwd
#$ -N deepsearch_data
#$ -l cpu_4=1
#$ -l h_rt=2:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_data.$JOB_ID.log

set -euo pipefail

module purge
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
export PYTHONNOUSERSITE=1
export DATASET_PATH="${DATASET_PATH:-VerlTool/deepsearch}"
export CACHE_REPO="${CACHE_REPO:-VerlTool/deepsearch}"

mkdir -p \
  "$LOG_ROOT" "$DATA_ROOT/deepsearch" "$BS_ROOT/cache/deepsearch" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" \
  "$REPO_ROOT/data" "$HOME/.verl_cache"

cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
date
git rev-parse HEAD 2>/dev/null || true
"$CONDA_ENVS_PATH/verltool/bin/python" --version
"$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
import datasets, huggingface_hub, pandas, pyarrow
print("datasets", datasets.__version__)
print("huggingface_hub", huggingface_hub.__version__)
print("pandas", pandas.__version__)
print("pyarrow", pyarrow.__version__)
PY

ln -sfn "$DATA_ROOT/deepsearch" "$REPO_ROOT/data/deepsearch"

"$CONDA_ENVS_PATH/verltool/bin/python" examples/data_preprocess/deepsearch.py \
  --dataset_path="$DATASET_PATH" \
  --output_directory="$DATA_ROOT/deepsearch"

"$CONDA_ENVS_PATH/verltool/bin/huggingface-cli" download "$CACHE_REPO" google_search_cache.jsonl \
  --local-dir "$BS_ROOT/cache/deepsearch" \
  --repo-type dataset

ln -sfn "$BS_ROOT/cache/deepsearch/google_search_cache.jsonl" "$HOME/.verl_cache/google_search_cache.jsonl"
ln -sfn "$BS_ROOT/cache/deepsearch/google_search_cache.jsonl" "$HOME/.verl_cache/google_search_basic_cache.jsonl"

ls -lh "$DATA_ROOT/deepsearch"
ls -lh "$BS_ROOT/cache/deepsearch/google_search_cache.jsonl" "$HOME/.verl_cache/google_search_basic_cache.jsonl"

"$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch")
for name in [
    "hard_search_1k.parquet",
    "gaia_test.parquet",
    "hle_test.parquet",
    "webwalker_test.parquet",
    "xbench_test.parquet",
]:
    path = root / name
    df = pd.read_parquet(path)
    print(path, df.shape, list(df.columns))
    print(df.head(1).to_dict(orient="records"))
PY

date
