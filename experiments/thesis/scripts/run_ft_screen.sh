#!/bin/bash
# Screening run for the FT-Transformer tokenizer (v8), Multiclass only.
#
# Three arms, but only two are trained here:
#   A  v7 dense tokenizer, all features   -> already exists as checkpoints_v7_selection_study
#   B  v7 dense tokenizer, top-256        -> trained here
#   C  v8 FT tokenizer,    top-256        -> trained here
#
# B is not optional. Without it, C - A would confound the tokenizer change with the feature
# budget, and either one alone could account for a difference.
#
# Everything except the tokenizer and the budget matches run_selection_study.sh exactly,
# including --epochs 300 with no early stopping, so arm A can be reused rather than retrained.
# --log_test_curve records the test curve for the selection-rule analysis only; the training
# loop never reads it (grep test_curve in train_v7.py).

set -e
PYTHON=/app/.venv/bin/python
TRAIN=/app/training_framework/main_model/train_v7.py
BASE_OUT=/app/training_log/checkpoints_v8_ft_screen

DATASETS=("adni" "oasis" "aibl")
LABEL_MODE="Multiclass"
FOLDS=(0 1 2 3 4)
FEATURE_BUDGET=256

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

TOTAL=$(( 2 * ${#DATASETS[@]} * ${#FOLDS[@]} ))
echo "Planned: ${TOTAL} runs (arms B and C) x ${EPOCHS} epochs"
echo "Started: $(date)"
DONE=0

for ARM in B C; do
  if [ "$ARM" = "B" ]; then
    MODEL_ARGS="--model_version v7"
  else
    MODEL_ARGS="--model_version v8 --tokenizer ft"
  fi

  for DATASET in "${DATASETS[@]}"; do
    case $DATASET in
      adni)  DATA_DIR=/app/adni_pet_clinical_aseg_package ;;
      oasis) DATA_DIR=/app/oasis_pet_clinical_aseg_package ;;
      aibl)  DATA_DIR=/app/aibl_pet_clinical_aseg_package ;;
    esac

    for FOLD in "${FOLDS[@]}"; do
      DONE=$(( DONE + 1 ))
      RUN="arm${ARM}_${DATASET}_label${LABEL_MODE}_fold${FOLD}"
      OUT="${BASE_OUT}/${RUN}"

      if [ -f "${OUT}/results.json" ]; then
        echo "[SKIP ${DONE}/${TOTAL}] ${RUN}"
        continue
      fi

      echo "[RUN ${DONE}/${TOTAL}] ${RUN}  $(date +%H:%M:%S)"
      mkdir -p "$OUT"
      $PYTHON $TRAIN \
        --dataset $DATASET --data_dir $DATA_DIR \
        --modalities clinical,mri,pet --label_mode $LABEL_MODE \
        $MODEL_ARGS --feature_budget $FEATURE_BUDGET \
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
        --output_dir "$OUT" > "${OUT}.log" 2>&1 || {
          echo "  FAILED — see ${OUT}.log"; continue; }
    done
  done
done

echo "Finished: $(date)"
