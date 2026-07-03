#!/bin/bash
#$ -cwd
#$ -N skysql_data
#$ -l cpu_8=1
#$ -l h_rt=12:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_data.$JOB_ID.log

set -euo pipefail
set -x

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
export SKYSQL_ROOT=$DATA_ROOT/skysql
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export PYTHONNOUSERSITE=1
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export SKYSQL_MODEL_ID="${SKYSQL_MODEL_ID:-Qwen/Qwen2.5-Coder-7B-Instruct}"
export DOWNLOAD_MODEL="${DOWNLOAD_MODEL:-1}"

mkdir -p "$LOG_ROOT" "$LOG_ROOT/env" "$SKYSQL_ROOT" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"

cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
date
git rev-parse HEAD 2>/dev/null || true
df -h "$WORK" "$BS_ROOT" || true

conda activate "$CONDA_ENVS_PATH/verltool"

# Official README asks for `uv pip install -e .[sql_tool]`; the only SQL extra is sqlparse.
python -m pip install -e ".[sql_tool]"

python - <<'PY'
import datasets
import fire
import func_timeout
import huggingface_hub
import pandas
import sqlparse
print("datasets", datasets.__version__)
print("fire", fire.__version__)
print("func_timeout", func_timeout.__version__ if hasattr(func_timeout, "__version__") else "unknown")
print("huggingface_hub", huggingface_hub.__version__)
print("pandas", pandas.__version__)
print("sqlparse", sqlparse.__version__)
PY
python -m pip freeze > "$LOG_ROOT/env/pip_freeze_skysql.${JOB_ID:-manual}.txt"

if [[ ! -d "$SKYSQL_ROOT/databases" ]]; then
  huggingface-cli download \
    --local-dir "$SKYSQL_ROOT" \
    --repo-type dataset \
    VerlTool/SkyRL-SQL-Reproduction \
    databases.zip
  unzip -q -n "$SKYSQL_ROOT/databases.zip" -d "$SKYSQL_ROOT"
fi

if [[ ! -f "$SKYSQL_ROOT/train.parquet" || ! -f "$SKYSQL_ROOT/test.parquet" ]]; then
  set +e
  python examples/data_preprocess/skysql/sql.py \
    --dataset_path VerlTool/SkyRL-SQL-Reproduction \
    --train_databases_dir "$SKYSQL_ROOT/databases" \
    --test_databases_dir "$SKYSQL_ROOT/databases" \
    --save_dir "$SKYSQL_ROOT"
  preprocess_status=$?
  set -e
  if [[ "$preprocess_status" != "0" ]]; then
    echo "examples/data_preprocess/skysql/sql.py exited with $preprocess_status."
    echo "Continuing only if train.parquet and test.parquet were already written before push_to_hub."
  fi
fi

test -f "$SKYSQL_ROOT/train.parquet"
test -f "$SKYSQL_ROOT/test.parquet"

python - <<'PY'
import os
from pathlib import Path
import datasets
import pandas as pd

root = Path(os.environ["SKYSQL_ROOT"])
for name in ["train.parquet", "test.parquet"]:
    path = root / name
    ds = datasets.load_dataset("parquet", data_files=str(path), split="train")
    print(path, "rows", len(ds), "columns", ds.column_names)
    print(ds[0])

test = datasets.load_dataset("parquet", data_files=str(root / "test.parquet"), split="train")
for source in sorted(test.unique("data_source")):
    out = root / f"test_{source}.parquet"
    if not out.exists():
        subset = test.filter(lambda x, source=source: x["data_source"] == source)
        subset.to_parquet(str(out))
    subset_df = pd.read_parquet(out)
    print(out, subset_df.shape)
PY

python - <<'PY'
import os
from pathlib import Path
import pandas as pd
from verl_tool.servers.tools.utils.sql_executor import score, sql_observation

root = Path(os.environ["SKYSQL_ROOT"])
required = [
    "train.parquet",
    "test_spider_dev.parquet",
    "test_spider_dk.parquet",
    "test_spider_test.parquet",
    "test_spider_syn.parquet",
    "test_spider_realistic.parquet",
]
for rel in required:
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    print(path, df.shape)
    row = df.iloc[0]
    extra = row["extra_info"]
    db_path = extra["db_path"]
    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    meta = {
        "db_id": extra.get("db_id"),
        "gold_sql": extra.get("gt_sql"),
        "cmp_method": "bird",
        "db_path": db_path,
    }
    s, _, msg = score(extra["gt_sql"], meta)
    print(rel, "first_gold_score", s, "msg", msg[:120] if msg else "")
    print(rel, "first_gold_observation", sql_observation(extra["gt_sql"], meta)[:500])
PY

if [[ "$DOWNLOAD_MODEL" == "1" ]]; then
  python - <<'PY'
import os
from huggingface_hub import snapshot_download
model_id = os.environ["SKYSQL_MODEL_ID"]
path = snapshot_download(
    repo_id=model_id,
    cache_dir=os.environ["HF_HUB_CACHE"],
    local_files_only=False,
)
print("SKYSQL_MODEL_ID", model_id)
print("SKYSQL_MODEL_PATH", path)
PY
fi

find "$SKYSQL_ROOT" -maxdepth 2 -type f -printf "%p %s bytes\n" | sort
date
