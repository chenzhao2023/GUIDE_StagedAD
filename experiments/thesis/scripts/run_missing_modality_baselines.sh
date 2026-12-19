#!/bin/bash
# Retrain every classical baseline on each modality SUBSET.
#
# This is the strong control for missing_modality_eval.py. Zero- or mean-imputing a block the
# model was trained to expect measures how gracefully it degrades; training without the block
# measures what a site that never has that scan would actually deploy. The second is the
# comparison UDD has to beat for the missing-modality claim to mean anything.
#
# The full set (clinical,mri,pet) is deliberately absent from MODALITY_SETS — those runs
# already exist and are reused.

set -e
PYTHON=/app/.venv/bin/python

DATASETS=("adni" "oasis" "aibl")
LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI" "Binary_MCI_AD")
FOLDS=(0 1 2 3 4)
MODALITY_SETS=("clinical" "clinical,mri" "clinical,pet")
SEED=42
N_SPLITS=5

# Spelled out rather than left to train_classical.py's argparse defaults. An earlier version
# omitted these; every model happened to match its default except Random Forest, whose default
# max_depth is None while the full-modality baselines were trained with 10. That made the
# subset runs deeper than the runs they are compared against.
SVM_KERNEL=rbf; SVM_C=1.0; SVM_GAMMA=scale
RF_N_ESTIMATORS=300; RF_MAX_DEPTH=10; RF_MIN_SAMPLES_LEAF=1
LR_C=1.0; LR_MAX_ITER=2000
KNN_N_NEIGHBORS=5; KNN_WEIGHTS=uniform

TOTAL=$(( 5 * ${#DATASETS[@]} * ${#LABEL_MODES[@]} * ${#FOLDS[@]} * ${#MODALITY_SETS[@]} ))
echo "Planned: ${TOTAL} runs"
echo "Started: $(date)"
DONE=0

for DATASET in "${DATASETS[@]}"; do
  case $DATASET in
    adni)  DATA_DIR=/app/adni_pet_clinical_aseg_package ;;
    oasis) DATA_DIR=/app/oasis_pet_clinical_aseg_package ;;
    aibl)  DATA_DIR=/app/aibl_pet_clinical_aseg_package ;;
  esac

  for LABEL_MODE in "${LABEL_MODES[@]}"; do
    for MODS in "${MODALITY_SETS[@]}"; do
      for FOLD in "${FOLDS[@]}"; do

        # Directory name must match what train_classical.py / train_xgboost.py build, so an
        # interrupted run can be restarted without redoing finished work.
        MOD_TAG=$(echo "$MODS" | tr ',' '\n' | grep -E '^(clinical|mri|pet)$' | \
                  awk 'BEGIN{o["clinical"]=1;o["mri"]=2;o["pet"]=3} {print o[$0]"\t"$0}' | \
                  sort -n | cut -f2 | paste -sd_ -)

        for MODEL in svm random_forest logistic_regression knn; do
          case $MODEL in
            svm)                 OUT=/app/training_log/svm_baseline
                                 NAME="svm_${DATASET}_label${LABEL_MODE}_${MOD_TAG}_kernel${SVM_KERNEL}_C${SVM_C}_gamma${SVM_GAMMA}_seed${SEED}_fold${FOLD}"
                                 HP="--svm_kernel $SVM_KERNEL --svm_c $SVM_C --svm_gamma $SVM_GAMMA" ;;
            random_forest)       OUT=/app/training_log/random_forest
                                 NAME="rf_${DATASET}_label${LABEL_MODE}_${MOD_TAG}_nest${RF_N_ESTIMATORS}_depth${RF_MAX_DEPTH}_minleaf${RF_MIN_SAMPLES_LEAF}_seed${SEED}_fold${FOLD}"
                                 HP="--rf_n_estimators $RF_N_ESTIMATORS --rf_max_depth $RF_MAX_DEPTH --rf_min_samples_leaf $RF_MIN_SAMPLES_LEAF" ;;
            logistic_regression) OUT=/app/training_log/logistic_regression
                                 NAME="lr_${DATASET}_label${LABEL_MODE}_${MOD_TAG}_C${LR_C}_maxiter${LR_MAX_ITER}_seed${SEED}_fold${FOLD}"
                                 HP="--lr_c $LR_C --lr_max_iter $LR_MAX_ITER" ;;
            knn)                 OUT=/app/training_log/knn
                                 NAME="knn_${DATASET}_label${LABEL_MODE}_${MOD_TAG}_k${KNN_N_NEIGHBORS}_weights${KNN_WEIGHTS}_seed${SEED}_fold${FOLD}"
                                 HP="--knn_n_neighbors $KNN_N_NEIGHBORS --knn_weights $KNN_WEIGHTS" ;;
          esac
          DONE=$(( DONE + 1 ))
          if [ -f "${OUT}/${NAME}/results.json" ]; then continue; fi
          $PYTHON /app/model/ClassicalML/train_classical.py \
            --model_type $MODEL --dataset $DATASET --data_dir $DATA_DIR \
            --label_mode $LABEL_MODE --modalities "$MODS" $HP \
            --normalize --n_splits $N_SPLITS --fold $FOLD --seed $SEED \
            --output_dir $OUT > /dev/null
        done

        DONE=$(( DONE + 1 ))
        XGB_NAME="xgb_${DATASET}_label${LABEL_MODE}_${MOD_TAG}_nest300_depth4_lr0.05_sub0.8_col0.8_seed${SEED}_fold${FOLD}"
        if [ ! -f "/app/training_log/xgboost/${XGB_NAME}/results.json" ]; then
        $PYTHON /app/model/XGBoost/train_xgboost.py \
          --dataset $DATASET --data_dir $DATA_DIR \
          --label_mode $LABEL_MODE --modalities "$MODS" \
          --normalize --n_splits $N_SPLITS --fold $FOLD --seed $SEED \
          --output_dir /app/training_log/xgboost > /dev/null
        fi

        echo "[${DONE}/${TOTAL}] ${DATASET} | ${LABEL_MODE} | ${MODS} | fold${FOLD}  $(date +%H:%M:%S)"

      done
    done
  done
done

echo "Finished: $(date)"
