#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
SCRIPT=/app/training_framework/main_model/train_transfer_adapt.py
SOURCE_ROOT=/app/training_log/checkpoints_crossdataset
BASE_OUT=/app/training_log/checkpoints_transfer_grid

EPOCHS=100
FOLD=0
N_SPLITS=5

# Source-checkpoint naming must match run_crossdataset_grid.sh's RUN_NAME exactly.
DIM=64
DEPTH=2
HEADS=4
NUM_TOKENS=16
LR=0.00005
BS=32
DROPOUT_RATE=0.2
SEED=42

LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI")
COMBOS=("adni" "aibl" "oasis" "adni_aibl" "adni_oasis" "oasis_aibl" "adni_oasis_aibl")

# datasets already covered by each source combo (space-separated)
declare -A COMBO_DATASETS
COMBO_DATASETS["adni"]="adni"
COMBO_DATASETS["aibl"]="aibl"
COMBO_DATASETS["oasis"]="oasis"
COMBO_DATASETS["adni_aibl"]="adni aibl"
COMBO_DATASETS["adni_oasis"]="adni oasis"
COMBO_DATASETS["oasis_aibl"]="oasis aibl"
COMBO_DATASETS["adni_oasis_aibl"]="adni oasis aibl"

ALL_DATASETS="adni oasis aibl"

for LABEL_MODE in "${LABEL_MODES[@]}"; do
for COMBO in "${COMBOS[@]}"; do

  CKPT_DIR="${SOURCE_ROOT}/crossdataset_${COMBO}_label${LABEL_MODE}_dim${DIM}_depth${DEPTH}_heads${HEADS}_tok${NUM_TOKENS}_lr${LR}_bs${BS}_drop${DROPOUT_RATE}_seed${SEED}_fold${FOLD}"
  CKPT_PATH="${CKPT_DIR}/best_model.pt"

  if [ ! -f "$CKPT_PATH" ]; then
    echo "[SKIP-missing-source] combo=${COMBO} | ${LABEL_MODE} (no checkpoint at ${CKPT_PATH})"
    continue
  fi

  SOURCE_DATASETS="${COMBO_DATASETS[$COMBO]}"

  for TARGET in $ALL_DATASETS; do
    skip=0
    for s in $SOURCE_DATASETS; do
      if [ "$s" == "$TARGET" ]; then skip=1; fi
    done
    if [ "$skip" == "1" ]; then continue; fi

    RUN_NAME="transfer_${COMBO}_to_${TARGET}_label${LABEL_MODE}_fold${FOLD}"
    OUT_DIR="${BASE_OUT}/${RUN_NAME}"

    if [ -f "${OUT_DIR}/training_history.csv" ]; then
      echo "[SKIP] ${COMBO} -> ${TARGET} | ${LABEL_MODE}"
    else
      echo "============================================================"
      echo "[RUN] ${COMBO} -> ${TARGET} | ${LABEL_MODE}"
      echo "Source checkpoint: ${CKPT_PATH}"
      echo "Output: ${OUT_DIR}"
      echo "============================================================"

      $PYTHON $SCRIPT \
        --checkpoint "$CKPT_PATH" \
        --target_dataset $TARGET \
        --fold $FOLD \
        --n_splits $N_SPLITS \
        --epochs $EPOCHS \
        --output_dir "$OUT_DIR"
    fi

  done  # TARGET
done    # COMBO
done    # LABEL_MODE
