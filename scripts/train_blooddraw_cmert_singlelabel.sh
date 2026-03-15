#!/bin/bash
#SBATCH --job-name=cmert_bd_train_sl
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_blooddraw_singlelabel_train_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200

set -euo pipefail

REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
BASE_SCRIPT="${REPO_ROOT}/scripts/train_blooddraw_cmert_multilabel.sh"
TARGET_PERFRAME_DIR="${REPO_ROOT}/data/BloodDraw/target_perframe_singlelabel"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Base training script not found: ${BASE_SCRIPT}"
  exit 1
fi
if [[ ! -d "${TARGET_PERFRAME_DIR}" ]]; then
  echo "Missing single-label targets: ${TARGET_PERFRAME_DIR}"
  echo "Run notebook to generate target_perframe_singlelabel first."
  exit 1
fi

# Feature preset:
# - rvm: single-stream RGB RVM features
# - dinov3_videomaev2: two-stream DINOv3 + VideoMAEv2
FEATURE_PRESET="${FEATURE_PRESET:-dinov3_videomaev2}"
case "${FEATURE_PRESET}" in
  rvm)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_rvm_blooddraw_singlelabel_1x.yaml"
    ;;
  dinov3_videomaev2|dinov3+videomaev2|twostream_dinov3_videomaev2)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_dinov3_videomaev2_blooddraw_singlelabel_1x.yaml"
    ;;
  *)
    echo "Unsupported FEATURE_PRESET=${FEATURE_PRESET}. Use rvm | dinov3_videomaev2."
    exit 1
    ;;
esac

export FEATURE_PRESET
export CONFIG_FILE_REL="${CONFIG_FILE_REL:-${DEFAULT_CONFIG_FILE_REL}}"
export RUN_BEST_METRIC="${RUN_BEST_METRIC:-det_map}"
export RUN_BEST_MODE="${RUN_BEST_MODE:-max}"
export RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_lbl-single}"

echo "Launching BloodDraw single-label training"
echo "FEATURE_PRESET=${FEATURE_PRESET}"
echo "Config: ${CONFIG_FILE_REL}"
echo "Best metric: ${RUN_BEST_METRIC} (${RUN_BEST_MODE})"
echo "Session suffix: ${RUN_SESSION_SUFFIX}"

bash "${BASE_SCRIPT}"
