#!/bin/bash
#$ -cwd
#$ -N ray_hidepid
#$ -l cpu_8=1
#$ -l h_rt=1:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/ray_hidepid.$JOB_ID.log

set -euo pipefail

module purge
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export PIP_CACHE_DIR=$JOB_TMP/pip-cache
export PYTHONNOUSERSITE=1
export VERLTOOL_RAY_HIDEPID_COMPAT=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

mkdir -p "$LOG_ROOT/env" "$PIP_CACHE_DIR"

conda activate "$CONDA_ENVS_PATH/verltool"
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
mount | grep ' /proc ' || true

python -m pip install 'ray==2.55.1' 'numpy<2.0.0'

python - <<'PY'
import os
import ray
from verl_tool.trainer.ray_compat import patch_ray_for_hidepid

ray_tmp = os.path.join(os.environ.get("T4TMPDIR", os.environ.get("TMPDIR", "/tmp")), "ray_sanity")
print("ray", ray.__version__)
print("ray_tmp", ray_tmp)
patch_ray_for_hidepid()
ray.init(num_cpus=2, include_dashboard=False, _temp_dir=ray_tmp)
print("resources", ray.cluster_resources())
ray.shutdown()
PY

python -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool_ray255_hidepid.$JOB_ID.txt"
python -m pip check > "$LOG_ROOT/env/pip_check_verltool_ray255_hidepid.$JOB_ID.txt" || true
date
