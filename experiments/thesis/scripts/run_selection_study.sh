#!/bin/bash
# Which validation-based checkpoint-selection rule generalises best?
#
# UDD drops 0.053 from validation to test where XGBoost drops 0.0016 (compare_baselines.ipynb,
# Part 3b). Selecting the checkpoint by argmax over a 79-281 sample validation curve is one
# candidate cause: the maximum of a noisy curve is biased upward, and the bias grows with how
# noisy the curve is. This measures whether a different rule does better.
#
# One training pass per combination logs BOTH curves, so every rule is then evaluated
# retrospectively from the same run — no rule gets its own training, and none of them can
# differ by training randomness. --log_test_curve exists only for that retrospective scoring;
# the training loop never reads it (grep test_curve in train_v7.py).
#
# Early stopping is OFF here on purpose: it is itself driven by the selection metric, so
# leaving it on would truncate each curve differently and the rules would not be comparable.

set -e
PYTHON=/app/.venv/bin/python
TRAIN=/app/training_framework/main_model/train_v7.py
BASE_OUT=/app/training_log/checkpoints_v7_selection_study

DATASETS=("adni" "oasis" "aibl")
LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI" "Binary_MCI_AD")
FOLDS=(0 1 2 3 4)

# v7joint's deployed configuration, from run_trainjoint.sh — the point is to study the
# selection rule, so everything else must stay where it is.
EPOCHS=300
LR=0.00005
BS=32
SEED=42
DIM=64
DEPTH=2
HEADS=4
NUM_TOKENS=1
DROPOUT=0.2
LAMBDA_EPOCHS=50
CVAE_WEIGHT=0.1
CVAE_BETA=1.0
CVAE_GAMMA=0.1
CVAE_LATENT=64
CVAE_HIDDEN=256
CVAE_DROP=0.3

TOTAL=$(( ${#DATASETS[@]} * ${#LABEL_MODES[@]} * ${#FOLDS[@]} ))
echo "Planned: ${TOTAL} runs x ${EPOCHS} epochs"
echo "Started: $(date)"
DONE=0

for DATASET in "${DATASETS[@]}"; do
  case $DATASET in
    adni)  DATA_DIR=/app/adni_pet_clinical_aseg_package ;;
    oasis) DATA_DIR=/app/oasis_pet_clinical_aseg_package ;;
    aibl)  DATA_DIR=/app/aibl_pet_clinical_aseg_package ;;
  esac

  for LABEL_MODE in "${LABEL_MODES[@]}"; do
    for FOLD in "${FOLDS[@]}"; do
      DONE=$(( DONE + 1 ))
      RUN="sel_${DATASET}_label${LABEL_MODE}_fold${FOLD}"
      OUT="${BASE_OUT}/${RUN}"

      if [ -f "${OUT}/training_history.csv" ]; then
        echo "[SKIP ${DONE}/${TOTAL}] ${RUN}"
        continue
      fi

      echo "[RUN ${DONE}/${TOTAL}] ${RUN}  $(date +%H:%M:%S)"
      $PYTHON $TRAIN \
        --dataset $DATASET --data_dir $DATA_DIR \
        --modalities clinical,mri,pet --label_mode $LABEL_MODE \
        --epochs $EPOCHS --batch_size $BS --lr $LR --seed $SEED \
        --dim $DIM --depth $DEPTH --heads $HEADS --num_tokens $NUM_TOKENS \
        --dropout_rate $DROPOUT --attention_dropout $DROPOUT \
        --lambda_epochs $LAMBDA_EPOCHS --normalize \
        --n_splits 5 --fold $FOLD \
        --use_cvae --cvae_joint_training \
        --cvae_weight $CVAE_WEIGHT --cvae_beta $CVAE_BETA --cvae_gamma $CVAE_GAMMA \
        --cvae_latent_dim $CVAE_LATENT --cvae_hidden_dim $CVAE_HIDDEN \
        --cvae_joint_drop_pet_prob $CVAE_DROP --cvae_joint_drop_mri_prob $CVAE_DROP \
        --log_test_curve --discard_checkpoint \
        --output_dir $OUT > "${OUT}.log" 2>&1 || {
          echo "  FAILED — see ${OUT}.log"; continue; }
    done
  done
done

echo "Finished: $(date)"
