#!/bin/bash
#SBATCH --job-name=cmert_bd_train
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_blooddraw_train_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200
##SBATCH --exclude=c0900a-s5

set -euo pipefail

pwd; hostname; date

# -------- User-configurable block --------
REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
CONTAINER="/orange/yonghui.wu/chengpeng/red/PARADIAM/demo/vllm-084"
CONTAINER_PYTHON="/usr/bin/python3.12"
TRAIN_SCRIPT="${REPO_ROOT}/main.py"
OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR_OVERRIDE:-checkpoints/BloodDraw}"

# Feature preset:
# - rvm: single-stream RGB RVM feature training
# - dinov3_videomaev2: two-stream DINOv3 (visual) + VideoMAEv2 (motion)
FEATURE_PRESET="${FEATURE_PRESET:-dinov3_videomaev2}" # rvm | dinov3_videomaev2

case "${FEATURE_PRESET}" in
  rvm)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_rvm_blooddraw_multilabel_1x.yaml"
    DEFAULT_RUN_ENCODER="rvmh"
    DEFAULT_RUN_MODALITY="visual"
    DEFAULT_RUN_VISUAL_FEATURE="features/rvm/rvm-huge_pool-mean_patch/rgb_blooddraw_rvm_h"
    DEFAULT_RUN_MOTION_FEATURE="${DEFAULT_RUN_VISUAL_FEATURE}"
    DEFAULT_RUN_OBJECT_FEATURE="${DEFAULT_RUN_VISUAL_FEATURE}"
    ;;
  dinov3_videomaev2|dinov3+videomaev2|twostream_dinov3_videomaev2)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_dinov3_videomaev2_blooddraw_multilabel_1x.yaml"
    DEFAULT_RUN_ENCODER="dinov3_vmaev2h"
    DEFAULT_RUN_MODALITY="twostream"
    DEFAULT_RUN_VISUAL_FEATURE="features/dinov3/local-dinov3_vith16plus-dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5/rgb_blooddraw_dinov3"
    DEFAULT_RUN_MOTION_FEATURE="features/videomaev2/OpenGVLab--VideoMAEv2-Huge/flow_blooddraw_videomaev2"
    DEFAULT_RUN_OBJECT_FEATURE="${DEFAULT_RUN_MOTION_FEATURE}"
    ;;
  *)
    echo "Unsupported FEATURE_PRESET=${FEATURE_PRESET}. Use rvm | dinov3_videomaev2."
    exit 1
    ;;
esac

CONFIG_FILE_REL="${CONFIG_FILE_REL:-${DEFAULT_CONFIG_FILE_REL}}"
CONFIG_FILE="${REPO_ROOT}/${CONFIG_FILE_REL}"

# Run tag knobs (also applied as config overrides).
RUN_ENCODER="${RUN_ENCODER:-${DEFAULT_RUN_ENCODER}}"
RUN_MODALITY="${RUN_MODALITY:-${DEFAULT_RUN_MODALITY}}"  # visual|motion|twostream
RUN_VISUAL_FEATURE="${RUN_VISUAL_FEATURE:-${DEFAULT_RUN_VISUAL_FEATURE}}"
RUN_MOTION_FEATURE="${RUN_MOTION_FEATURE:-${DEFAULT_RUN_MOTION_FEATURE}}"
RUN_OBJECT_FEATURE="${RUN_OBJECT_FEATURE:-${DEFAULT_RUN_OBJECT_FEATURE}}"
# View policy for feature suffixes:
# - pro1: train/test use __pro1 only
# - both: train uses __pro1 + __pro3, test/validation use __pro1 only
TRAIN_VIEW_MODE="${TRAIN_VIEW_MODE:-pro1}"  # pro1|both
EVAL_VIEW_SUFFIX="${EVAL_VIEW_SUFFIX:-__pro1}"
LR_VALUES=("1e-4") #"5e-5"
RUN_BATCH_SIZE="16"
RUN_SEED="0"
RUN_FPS="4"
LONG_SEC_VALUES=("8") # "16" "32"
RUN_LONG_SAMPLE_RATE="1"
WORK_SEC_VALUES=("4")
RUN_WORK_SAMPLE_RATE="1"
CONTEXT_SEC_VALUES=("1.0" "2.0")
RUN_CONTEXT_SAMPLE_RATE="1"
RUN_ANTICIPATION_SECONDS="1"
FUTURE_SEC_VALUES=("4") #"2"
RUN_FUTURE_SAMPLE_RATE="1"
RUN_SAVE_BEST_ONLY="True"
RUN_BEST_METRIC="det_map"
RUN_BEST_MODE="max"
RUN_BEST_START_EPOCH="1"
RUN_BEST_FILENAME="best.pth"
RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-}"
# Optional DATA.DATA_INFO override (absolute or repo-relative).
RUN_DATA_INFO="${RUN_DATA_INFO:-}"
ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL="0"

# Cache root for all major caches during container execution.
CACHE_ROOT="${REPO_ROOT}/cache"
# ----------------------------------------

mkdir -p "${REPO_ROOT}/logs" "${CACHE_ROOT}"
cd "${REPO_ROOT}"

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
  echo "Training script not found: ${TRAIN_SCRIPT}"
  exit 1
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Config not found: ${CONFIG_FILE}"
  exit 1
fi

if [[ -n "${RUN_DATA_INFO}" ]]; then
  if [[ "${RUN_DATA_INFO}" = /* ]]; then
    RUN_DATA_INFO_RESOLVED="${RUN_DATA_INFO}"
  else
    RUN_DATA_INFO_RESOLVED="${REPO_ROOT}/${RUN_DATA_INFO}"
  fi
  if [[ ! -f "${RUN_DATA_INFO_RESOLVED}" ]]; then
    echo "RUN_DATA_INFO file not found: ${RUN_DATA_INFO_RESOLVED}"
    exit 1
  fi
else
  RUN_DATA_INFO_RESOLVED=""
fi

if [[ ! -d "${CONTAINER}" ]]; then
  echo "Container not found: ${CONTAINER}"
  exit 1
fi

WITH_VISUAL=0
WITH_MOTION=0
if [[ "${RUN_MODALITY}" == "twostream" ]]; then
  WITH_VISUAL=1
  WITH_MOTION=1
elif [[ "${RUN_MODALITY}" == "visual" ]]; then
  WITH_VISUAL=1
elif [[ "${RUN_MODALITY}" == "motion" ]]; then
  WITH_MOTION=1
else
  echo "Unsupported RUN_MODALITY=${RUN_MODALITY}. Use visual|motion|twostream."
  exit 1
fi

if [[ "${WITH_VISUAL}" == "1" && ! -d "${REPO_ROOT}/data/BloodDraw/${RUN_VISUAL_FEATURE}" ]]; then
  echo "Visual feature directory not found: ${REPO_ROOT}/data/BloodDraw/${RUN_VISUAL_FEATURE}"
  exit 1
fi

if [[ "${WITH_MOTION}" == "1" && ! -d "${REPO_ROOT}/data/BloodDraw/${RUN_MOTION_FEATURE}" ]]; then
  echo "Motion feature directory not found: ${REPO_ROOT}/data/BloodDraw/${RUN_MOTION_FEATURE}"
  exit 1
fi

case "${TRAIN_VIEW_MODE}" in
  pro1)
    RUN_TRAIN_FEATURE_SUFFIXES="['__pro1']"
    ;;
  both)
    RUN_TRAIN_FEATURE_SUFFIXES="['__pro1','__pro3']"
    ;;
  *)
    echo "Unsupported TRAIN_VIEW_MODE=${TRAIN_VIEW_MODE}. Use pro1|both."
    exit 1
    ;;
esac

TRAIN_VIEW_MODE_TAG="${TRAIN_VIEW_MODE//[^a-zA-Z0-9._-]/_}"
EVAL_VIEW_SUFFIX_TAG="${EVAL_VIEW_SUFFIX#__}"
EVAL_VIEW_SUFFIX_TAG="${EVAL_VIEW_SUFFIX_TAG//[^a-zA-Z0-9._-]/_}"
if [[ -z "${EVAL_VIEW_SUFFIX_TAG}" ]]; then
  EVAL_VIEW_SUFFIX_TAG="none"
fi

# Cache settings: force all major caches into CMeRT/cache
export HF_HOME="${CACHE_ROOT}"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/transformers"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/huggingface_hub"
export HF_DATASETS_CACHE="${CACHE_ROOT}/datasets"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export PYTHONUNBUFFERED=1

mkdir -p "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

export SINGULARITYENV_HF_HOME="${HF_HOME}"
export SINGULARITYENV_TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
export SINGULARITYENV_HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
export SINGULARITYENV_HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export SINGULARITYENV_TORCH_HOME="${TORCH_HOME}"
export SINGULARITYENV_XDG_CACHE_HOME="${XDG_CACHE_HOME}"
export SINGULARITYENV_PYTHONUNBUFFERED=1

# Avoid site-default CPU binding conflicts when launching a step via srun.
export SLURM_CPU_BIND=none

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Repo: ${REPO_ROOT}"
echo "Feature preset: ${FEATURE_PRESET}"
echo "Config: ${CONFIG_FILE}"
echo "Container: ${CONTAINER}"
echo "Output dir override: ${OUTPUT_DIR_OVERRIDE}"
echo "Input modality: ${RUN_MODALITY}"
echo "Visual feature: ${RUN_VISUAL_FEATURE}"
echo "Motion feature: ${RUN_MOTION_FEATURE}"
echo "Object feature: ${RUN_OBJECT_FEATURE}"
echo "Data info override: ${RUN_DATA_INFO_RESOLVED:-<from config>}"
echo "Train view mode: ${TRAIN_VIEW_MODE}"
echo "Train suffixes: ${RUN_TRAIN_FEATURE_SUFFIXES}"
echo "Eval suffix (test/validation): ${EVAL_VIEW_SUFFIX}"
echo "LR sweep: ${LR_VALUES[*]}"
echo "Long-memory-second sweep: ${LONG_SEC_VALUES[*]}"
echo "Work-second sweep: ${WORK_SEC_VALUES[*]}"
echo "Context-second sweep: ${CONTEXT_SEC_VALUES[*]}"
echo "Future-second sweep: ${FUTURE_SEC_VALUES[*]}"
echo "Temporal params (fixed except lt/st/np/nf): lt=<sweep>/${RUN_LONG_SAMPLE_RATE}, st=<sweep>/${RUN_WORK_SAMPLE_RATE}, np=<sweep>/${RUN_CONTEXT_SAMPLE_RATE}, ant=${RUN_ANTICIPATION_SECONDS}, nf=<sweep>/${RUN_FUTURE_SAMPLE_RATE}"
echo "Best-checkpoint mode: save_best_only=${RUN_SAVE_BEST_ONLY}, metric=${RUN_BEST_METRIC}, mode=${RUN_BEST_MODE}, start_epoch=${RUN_BEST_START_EPOCH}, filename=${RUN_BEST_FILENAME}"
echo "Session suffix: ${RUN_SESSION_SUFFIX:-<none>}"
echo "Fallback behavior: ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL=${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL}"
echo "################# GPU Status #################"
nvidia-smi || true
echo "#############################################"

SRUN_ARGS=(--cpu-bind=none)
SINGULARITY_ARGS=(--nv --bind /orange:/orange)
TOTAL_RUNS=$(( ${#LR_VALUES[@]} * ${#LONG_SEC_VALUES[@]} * ${#WORK_SEC_VALUES[@]} * ${#CONTEXT_SEC_VALUES[@]} * ${#FUTURE_SEC_VALUES[@]} ))
RUN_INDEX=0

for RUN_LR in "${LR_VALUES[@]}"; do
  for RUN_LONG_SECONDS in "${LONG_SEC_VALUES[@]}"; do
    for RUN_WORK_SECONDS in "${WORK_SEC_VALUES[@]}"; do
      for RUN_CONTEXT_SECONDS in "${CONTEXT_SEC_VALUES[@]}"; do
        for RUN_FUTURE_SECONDS in "${FUTURE_SEC_VALUES[@]}"; do
          RUN_INDEX=$((RUN_INDEX + 1))
          RUN_CONTEXT_SECONDS_TAG="${RUN_CONTEXT_SECONDS//./p}"
          RUN_FUTURE_SAMPLES=$(( RUN_FUTURE_SECONDS * RUN_FPS / RUN_FUTURE_SAMPLE_RATE ))
          RUN_FUT_MODULE_OVERRIDE="[[${RUN_FUTURE_SAMPLES}, 1, True],]"
          RUN_SESSION="enc-${RUN_ENCODER}_mod-${RUN_MODALITY}_view-${TRAIN_VIEW_MODE_TAG}_eval-${EVAL_VIEW_SUFFIX_TAG}_lr-${RUN_LR}_bs-${RUN_BATCH_SIZE}_seed-${RUN_SEED}_lt-${RUN_LONG_SECONDS}sx${RUN_LONG_SAMPLE_RATE}_st-${RUN_WORK_SECONDS}sx${RUN_WORK_SAMPLE_RATE}_np-${RUN_CONTEXT_SECONDS_TAG}sx${RUN_CONTEXT_SAMPLE_RATE}_ant-${RUN_ANTICIPATION_SECONDS}s_nf-${RUN_FUTURE_SECONDS}sx${RUN_FUTURE_SAMPLE_RATE}_fut-${RUN_FUTURE_SAMPLES}${RUN_SESSION_SUFFIX}"

          echo
          echo "===== Sweep run ${RUN_INDEX}/${TOTAL_RUNS} ====="
          echo "Session: ${RUN_SESSION}"
          echo "LR=${RUN_LR}, LONG_SECONDS=${RUN_LONG_SECONDS}, WORK_SECONDS=${RUN_WORK_SECONDS}, CONTEXT_SECONDS=${RUN_CONTEXT_SECONDS}, FUTURE_SECONDS=${RUN_FUTURE_SECONDS}"

          CMD=(
            "${CONTAINER_PYTHON}" "${TRAIN_SCRIPT}"
            --config_file "${CONFIG_FILE_REL}"
            OUTPUT_DIR "${OUTPUT_DIR_OVERRIDE}"
            OUTPUT_USE_CONFIG_PATH "False"
            INPUT.MODALITY "${RUN_MODALITY}"
            INPUT.VISUAL_FEATURE "${RUN_VISUAL_FEATURE}"
            INPUT.MOTION_FEATURE "${RUN_MOTION_FEATURE}"
            INPUT.OBJECT_FEATURE "${RUN_OBJECT_FEATURE}"
            INPUT.TRAIN_FEATURE_FILE_SUFFIXES "${RUN_TRAIN_FEATURE_SUFFIXES}"
            INPUT.FEATURE_FILE_SUFFIX_TEST "${EVAL_VIEW_SUFFIX}"
            INPUT.FEATURE_FILE_SUFFIX_VAL "${EVAL_VIEW_SUFFIX}"
            INPUT.FEATURE_FILE_SUFFIX "${EVAL_VIEW_SUFFIX}"
            DATA_LOADER.BATCH_SIZE "${RUN_BATCH_SIZE}"
            SOLVER.BASE_LR "${RUN_LR}"
            SEED "${RUN_SEED}"
            MODEL.LSTR.LONG_MEMORY_SECONDS "${RUN_LONG_SECONDS}"
            MODEL.LSTR.LONG_MEMORY_SAMPLE_RATE "${RUN_LONG_SAMPLE_RATE}"
            MODEL.LSTR.WORK_MEMORY_SECONDS "${RUN_WORK_SECONDS}"
            MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE "${RUN_WORK_SAMPLE_RATE}"
            MODEL.LSTR.CONTEXT_SECONDS "${RUN_CONTEXT_SECONDS}"
            MODEL.LSTR.CONTEXT_MEMORY_SAMPLE_RATE "${RUN_CONTEXT_SAMPLE_RATE}"
            MODEL.LSTR.ANTICIPATION_SECONDS "${RUN_ANTICIPATION_SECONDS}"
            MODEL.LSTR.FUTURE_SECONDS "${RUN_FUTURE_SECONDS}"
            MODEL.LSTR.FUTURE_SAMPLE_RATE "${RUN_FUTURE_SAMPLE_RATE}"
            MODEL.LSTR.FUT_MODULE "${RUN_FUT_MODULE_OVERRIDE}"
            SOLVER.SAVE_BEST_ONLY "${RUN_SAVE_BEST_ONLY}"
            SOLVER.BEST_METRIC "${RUN_BEST_METRIC}"
            SOLVER.BEST_MODE "${RUN_BEST_MODE}"
            SOLVER.BEST_START_EPOCH "${RUN_BEST_START_EPOCH}"
            SOLVER.BEST_FILENAME "${RUN_BEST_FILENAME}"
            SESSION "${RUN_SESSION}"
          )

          if [[ -n "${RUN_DATA_INFO_RESOLVED}" ]]; then
            CMD+=(
              DATA.DATA_INFO "${RUN_DATA_INFO_RESOLVED}"
            )
          fi

          echo "Running command:"
          printf ' %q' "${CMD[@]}"
          echo

          if ! srun "${SRUN_ARGS[@]}" singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"; then
            if [[ "${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL}" == "1" ]]; then
              echo "srun launch failed; retrying with direct singularity exec inside current allocation."
              singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"
            else
              echo "srun command failed; stopping sweep (set ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL=1 to enable fallback)."
              exit 1
            fi
          fi
        done
      done
    done
  done
done
