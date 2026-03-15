#!/bin/bash
#SBATCH --job-name=cmert_ba_train_sl_bal
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_bloodanalysis_singlelabel_balanced_train_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200

set -euo pipefail

REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
BASE_SCRIPT="${REPO_ROOT}/scripts/train_bloodanalysis_cmert_multilabel.sh"
BUILD_BALANCE_SCRIPT="${REPO_ROOT}/scripts/build_bloodanalysis_balanced_data_info.py"
BALANCED_DATA_INFO="${REPO_ROOT}/data/BloodAnalysis/data_info.bloodanalysis_singlelabel_balanced.json"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Base training script not found: ${BASE_SCRIPT}"
  exit 1
fi
if [[ ! -f "${BUILD_BALANCE_SCRIPT}" ]]; then
  echo "Balance builder script not found: ${BUILD_BALANCE_SCRIPT}"
  exit 1
fi

# Optional: rebuild balanced data-info before each train run.
REBUILD_BALANCED_DATA_INFO="${REBUILD_BALANCED_DATA_INFO:-1}"
if [[ "${REBUILD_BALANCED_DATA_INFO}" == "1" ]]; then
  python3 "${BUILD_BALANCE_SCRIPT}"
fi
if [[ ! -f "${BALANCED_DATA_INFO}" ]]; then
  echo "Balanced data-info not found: ${BALANCED_DATA_INFO}"
  exit 1
fi

export LABEL_MODE="${LABEL_MODE:-singlelabel}"
export CONFIG_FILE_REL="${CONFIG_FILE_REL:-configs/BloodAnalysis/cmert_dinov3_videomaev2_bloodanalysis_singlelabel_balanced_1x.yaml}"
export TARGET_PERFRAME_DIR="${TARGET_PERFRAME_DIR:-target_perframe_singlelabel}"
export RUN_BEST_METRIC="${RUN_BEST_METRIC:-det_map}"
export RUN_BEST_MODE="${RUN_BEST_MODE:-max}"
export RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_bal-rc}"

echo "Launching BloodAnalysis single-label balanced training"
echo "LABEL_MODE=${LABEL_MODE}"
echo "Config: ${CONFIG_FILE_REL}"
echo "Balanced data-info: ${BALANCED_DATA_INFO}"
echo "Target dir: ${TARGET_PERFRAME_DIR}"
echo "Best metric: ${RUN_BEST_METRIC} (${RUN_BEST_MODE})"
echo "Session suffix: ${RUN_SESSION_SUFFIX}"

bash "${BASE_SCRIPT}"
