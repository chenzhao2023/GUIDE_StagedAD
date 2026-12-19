#!/bin/bash
set -e

cd /app

PYTHON="/app/.venv/bin/python -u"
TRAIN_SCRIPT=/app/training_framework/cave/train_cvae.py

EPOCHS=1000
BS=32
LR=0.001
WEIGHT_DECAY=0.00001
SEED=42

LATENT_DIM=64
HIDDEN_DIM=256
DROPOUT=0.1
BETA=1.0
GAMMA=0.1

DROP_PET_PROB=0.4
DROP_MRI_PROB=0.4

BASE_OUT=/app/training_log/cvae_checkpoints_v3
NORM_FLAG="--normalize"

DATASETS=("adni" "oasis" "aibl")
LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI")

# K-fold cross-validation, matching run_train.sh so each CVAE pairs with the
# UDD checkpoint trained on the same dataset/label_mode/fold/seed.
N_SPLITS=5
FOLDS=(0 1 2 3 4)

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

    RUN_NAME="${DATASET}_label${LABEL_MODE}_lat${LATENT_DIM}_hid${HIDDEN_DIM}_ep${EPOCHS}_lr${LR}_seed${SEED}_fold${FOLD}"
    OUT_DIR="${BASE_OUT}/${RUN_NAME}"

    if [ -f "${OUT_DIR}/cvae_training_history.csv" ]; then
      echo "[SKIP] CVAE | ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
    else
      echo "============================================================"
      echo "[RUN] CVAE | ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
      echo "Output: ${OUT_DIR}"
      echo "============================================================"

      $PYTHON $TRAIN_SCRIPT \
        --dataset $DATASET \
        $DATASET_ARGS \
        --label_mode $LABEL_MODE \
        --n_splits $N_SPLITS \
        --fold $FOLD \
        --output_dir $OUT_DIR \
        --epochs $EPOCHS \
        --batch_size $BS \
        --lr $LR \
        --weight_decay $WEIGHT_DECAY \
        --seed $SEED \
        --latent_dim $LATENT_DIM \
        --hidden_dim $HIDDEN_DIM \
        --dropout $DROPOUT \
        --beta $BETA \
        --gamma $GAMMA \
        --drop_pet_prob $DROP_PET_PROB \
        --drop_mri_prob $DROP_MRI_PROB \
        $NORM_FLAG
    fi

  done  # FOLD
  done  # LABEL_MODE
done    # DATASET
