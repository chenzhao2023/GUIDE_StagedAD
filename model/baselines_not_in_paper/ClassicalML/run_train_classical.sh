#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/model/ClassicalML/train_classical.py

DATASETS=("adni" "oasis" "aibl")
LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI" "Binary_MCI_AD")
MODEL_TYPES=("svm" "random_forest" "logistic_regression" "knn")

N_SPLITS=5
FOLDS=(0 1 2 3 4)

SEED=42

# Plain, un-tuned defaults (same spirit as xgboost's un-tuned defaults) —
# match train_classical.py's argparse defaults, spelled out here so the run
# directory name (built in train_classical.py) stays predictable.
SVM_KERNEL=rbf
SVM_C=1.0
SVM_GAMMA=scale

RF_N_ESTIMATORS=300
RF_MAX_DEPTH=10
RF_MIN_SAMPLES_LEAF=1

LR_C=1.0
LR_MAX_ITER=2000

KNN_N_NEIGHBORS=5
KNN_WEIGHTS=uniform

declare -A MODEL_TAG=(
  [svm]="svm_baseline"
  [random_forest]="random_forest"
  [logistic_regression]="logistic_regression"
  [knn]="knn"
)
declare -A RUN_PREFIX=(
  [svm]="svm"
  [random_forest]="rf"
  [logistic_regression]="lr"
  [knn]="knn"
)

for MODEL_TYPE in "${MODEL_TYPES[@]}"; do

  BASE_OUT="/app/training_log/${MODEL_TAG[$MODEL_TYPE]}"

  case $MODEL_TYPE in
    svm)
      HP_ARGS="--svm_kernel $SVM_KERNEL --svm_c $SVM_C --svm_gamma $SVM_GAMMA"
      HP_TAG="kernel${SVM_KERNEL}_C${SVM_C}_gamma${SVM_GAMMA}"
      ;;
    random_forest)
      HP_ARGS="--rf_n_estimators $RF_N_ESTIMATORS --rf_max_depth $RF_MAX_DEPTH --rf_min_samples_leaf $RF_MIN_SAMPLES_LEAF"
      HP_TAG="nest${RF_N_ESTIMATORS}_depth${RF_MAX_DEPTH}_minleaf${RF_MIN_SAMPLES_LEAF}"
      ;;
    logistic_regression)
      HP_ARGS="--lr_c $LR_C --lr_max_iter $LR_MAX_ITER"
      HP_TAG="C${LR_C}_maxiter${LR_MAX_ITER}"
      ;;
    knn)
      HP_ARGS="--knn_n_neighbors $KNN_N_NEIGHBORS --knn_weights $KNN_WEIGHTS"
      HP_TAG="k${KNN_N_NEIGHBORS}_weights${KNN_WEIGHTS}"
      ;;
  esac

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

      RUN_NAME="${RUN_PREFIX[$MODEL_TYPE]}_${DATASET}_label${LABEL_MODE}_clinical_mri_pet_${HP_TAG}_seed${SEED}_fold${FOLD}"

      if [ -f "${BASE_OUT}/${RUN_NAME}/results.json" ]; then
        echo "[SKIP] ${MODEL_TYPE} | ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
      else
        echo "============================================================"
        echo "[RUN] ${MODEL_TYPE} | ${DATASET} | ${LABEL_MODE} | fold${FOLD}"
        echo "============================================================"

        $PYTHON $TRAIN_SCRIPT \
          --model_type $MODEL_TYPE \
          --dataset $DATASET \
          $DATASET_ARGS \
          --label_mode $LABEL_MODE \
          --n_splits $N_SPLITS \
          --fold $FOLD \
          --normalize \
          --seed $SEED \
          $HP_ARGS \
          --output_dir $BASE_OUT
      fi

    done  # FOLD
    done  # LABEL_MODE
  done    # DATASET
done      # MODEL_TYPE
