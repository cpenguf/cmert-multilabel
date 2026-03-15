#!/bin/bash
#SBATCH --job-name=cmert_ba_train_sl
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_bloodanalysis_singlelabel_train_%j.out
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

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Base training script not found: ${BASE_SCRIPT}"
  exit 1
fi

# Force single-label mode by default; still allows explicit user override.
export LABEL_MODE="${LABEL_MODE:-singlelabel}"
export CONFIG_FILE_REL="${CONFIG_FILE_REL:-configs/BloodAnalysis/cmert_dinov3_videomaev2_bloodanalysis_singlelabel_1x.yaml}"
export TARGET_PERFRAME_DIR="${TARGET_PERFRAME_DIR:-target_perframe_singlelabel}"
export RUN_BEST_METRIC="${RUN_BEST_METRIC:-det_map}"
export RUN_BEST_MODE="${RUN_BEST_MODE:-max}"

echo "Launching BloodAnalysis training in LABEL_MODE=${LABEL_MODE}"
echo "Config: ${CONFIG_FILE_REL}"
echo "Target dir: ${TARGET_PERFRAME_DIR}"
echo "Best metric: ${RUN_BEST_METRIC} (${RUN_BEST_MODE})"

bash "${BASE_SCRIPT}"
