#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/training_framework/main_model/train.py
BASE_OUT=/app/training_log/checkpoints_binary_model_v3_norm_fold

EPOCHS=1000
BS=32
LR=0.00005
WEIGHT_DECAY=0.00001
SEED=42

# UDD architecture
DIM=64
DEPTH=2
HEADS=4
NUM_TOKENS=1
DROPOUT_RATE=0.2
ATTENTION_DROPOUT=0.2
LAMBDA_EPOCHS=50

# CVAE hyperparameters
CVAE_WEIGHT=0.1
CVAE_BETA=1.0
CVAE_GAMMA=0.1
CVAE_LATENT=64
CVAE_HIDDEN=256

LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI")

# Only full-modality training. Missing-modality evaluation is done at
# inference time via CVAE reconstruction in evaluate_cvae_ablation.ipynb.
MODALITIES="clinical,mri,pet"
MODALITY_NAME="clinical_mri_pet"

MODEL_VERSIONS=("v3")

DATASETS=("adni" "oasis" "aibl")

# K-fold cross-validation. Set N_SPLITS=1 to use the original single split.
N_SPLITS=5
FOLDS=(0 1 2 3 4)

for MODEL_VERSION in "${MODEL_VERSIONS[@]}"; do
for DATASET in "${DATASETS[@]}"; do

  if [ "$DATASET" = "adni" ]; then
    DATASET_ARGS="--data_dir /app/adni_pet_clinical_aseg_package"
  elif [ "$DATASET" = "oasis" ]; then
    DATASET_ARGS="--data_dir /app/oasis_pet_clinical_aseg_package"
  else
    DATASET_ARGS="--data_dir /app/aibl_pet_clinical_aseg_package"
  fi

  for LABEL_MODE in "${LABEL_MODES[@]}"; do
  for FOLD in "${FOLDS[@]}"; do

    RUN_NAME="${MODEL_VERSION}_${DATASET}_label${LABEL_MODE}_${MODALITY_NAME}_dim${DIM}_depth${DEPTH}_heads${HEADS}_tok${NUM_TOKENS}_lr${LR}_bs${BS}_drop${DROPOUT_RATE}_seed${SEED}_fold${FOLD}"
    OUT_DIR="${BASE_OUT}/${RUN_NAME}"

    if [ -f "${OUT_DIR}/training_history.csv" ]; then
      echo "[SKIP] ${MODEL_VERSION} | ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
    else
      echo "============================================================"
      echo "[RUN] ${MODEL_VERSION} | ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
      echo "Output: ${OUT_DIR}"
      echo "============================================================"

      $PYTHON $TRAIN_SCRIPT \
        --model_version $MODEL_VERSION \
        --dataset $DATASET \
        $DATASET_ARGS \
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

  done  # FOLD
  done  # LABEL_MODE
done    # DATASET
done    # MODEL_VERSION
