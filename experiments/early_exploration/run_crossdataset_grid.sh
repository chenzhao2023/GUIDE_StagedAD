#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/training_framework/main_model/train_crossdataset.py
BASE_OUT=/app/training_log/checkpoints_crossdataset

EPOCHS=500
BS=32
LR=0.00005
WEIGHT_DECAY=0.00001
SEED=42

# UDD architecture — same as run_trainjoint.sh / train_v7.py's defaults.
DIM=64
DEPTH=2
HEADS=4
NUM_TOKENS=16
DROPOUT_RATE=0.2
ATTENTION_DROPOUT=0.2
LAMBDA_EPOCHS=50

LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI")
MODALITIES="clinical,mri,pet"

# Only fold 0. --fold/--n_splits are shared across every dataset in a run
# (each dataset still gets its own independent k-fold split internally).
N_SPLITS=5
FOLD=0

# All 7 non-empty subsets of {adni, oasis, aibl}: 3 single-dataset baselines,
# 3 pairwise combinations, 1 all-three combination.
DATASET_COMBOS=(
  "adni"
  "oasis"
  "aibl"
  "adni,oasis"
  "adni,aibl"
  "oasis,aibl"
  "adni,oasis,aibl"
)

for DATASETS in "${DATASET_COMBOS[@]}"; do
for LABEL_MODE in "${LABEL_MODES[@]}"; do

  COMBO_NAME="${DATASETS//,/_}"
  RUN_NAME="crossdataset_${COMBO_NAME}_label${LABEL_MODE}_dim${DIM}_depth${DEPTH}_heads${HEADS}_tok${NUM_TOKENS}_lr${LR}_bs${BS}_drop${DROPOUT_RATE}_seed${SEED}_fold${FOLD}"
  OUT_DIR="${BASE_OUT}/${RUN_NAME}"

  if [ -f "${OUT_DIR}/training_history.csv" ]; then
    echo "[SKIP] datasets=${DATASETS} | label_mode=${LABEL_MODE}"
  else
    echo "============================================================"
    echo "[RUN] datasets=${DATASETS} | label_mode=${LABEL_MODE}"
    echo "Output: ${OUT_DIR}"
    echo "============================================================"

    $PYTHON $TRAIN_SCRIPT \
      --datasets $DATASETS \
      --modalities $MODALITIES \
      --label_mode $LABEL_MODE \
      --epochs $EPOCHS \
      --batch_size $BS \
      --lr $LR \
      --weight_decay $WEIGHT_DECAY \
      --seed $SEED \
      --dim $DIM \
      --depth $DEPTH \
      --heads $HEADS \
      --num_tokens $NUM_TOKENS \
      --dropout_rate $DROPOUT_RATE \
      --attention_dropout $ATTENTION_DROPOUT \
      --lambda_epochs $LAMBDA_EPOCHS \
      --normalize \
      --n_splits $N_SPLITS \
      --fold $FOLD \
      --output_dir $OUT_DIR
  fi

done  # LABEL_MODE
done  # DATASETS
