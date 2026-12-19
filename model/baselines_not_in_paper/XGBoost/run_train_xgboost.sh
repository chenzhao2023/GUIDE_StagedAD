#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/model/XGBoost/train_xgboost.py
BASE_OUT=/app/training_log/xgboost

DATASETS=("adni" "oasis" "aibl")
LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI" "Binary_MCI_AD")

N_SPLITS=5
FOLDS=(0 1 2 3 4)

SEED=42
N_ESTIMATORS=300
MAX_DEPTH=4
LEARNING_RATE=0.05
SUBSAMPLE=0.8
COLSAMPLE_BYTREE=0.8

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

    RUN_NAME="xgb_${DATASET}_label${LABEL_MODE}_clinical_mri_pet_nest${N_ESTIMATORS}_depth${MAX_DEPTH}_lr${LEARNING_RATE}_sub${SUBSAMPLE}_col${COLSAMPLE_BYTREE}_seed${SEED}_fold${FOLD}"

    if [ -f "${BASE_OUT}/${RUN_NAME}/results.json" ]; then
      echo "[SKIP] ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
    else
      echo "============================================================"
      echo "[RUN] ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
      echo "============================================================"

      $PYTHON $TRAIN_SCRIPT \
        --dataset $DATASET \
        $DATASET_ARGS \
        --label_mode $LABEL_MODE \
        --n_splits $N_SPLITS \
        --fold $FOLD \
        --normalize \
        --seed $SEED \
        --n_estimators $N_ESTIMATORS \
        --max_depth $MAX_DEPTH \
        --learning_rate $LEARNING_RATE \
        --subsample $SUBSAMPLE \
        --colsample_bytree $COLSAMPLE_BYTREE \
        --output_dir $BASE_OUT
    fi

  done  # FOLD
  done  # LABEL_MODE
done    # DATASET
