#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/training_framework/main_model/train_v7.py
BASE_OUT=/app/training_log/checkpoints_v7_gridsearch_capacity

# The wd/dropout grid before this one found best_epoch=6..10 out of 500 across
# all 16 runs, with train_accuracy reaching 0.9975 — the model overfits almost
# immediately, so weight_decay never had time to act (all four wd values gave
# identical val_accuracy). That points at model capacity, not regularization
# strength, so this grid searches dim/depth/num_tokens instead.
EPOCHS=500
EARLY_STOP_PATIENCE=100
BS=32
LR=0.00005
SEED=42

HEADS=4
LAMBDA_EPOCHS=50
WEIGHT_DECAY=1e-5
DROPOUT=0.2

# CVAE hyperparameters — unchanged from run_trainjoint.sh / the wd-dropout grid,
# so the only thing varying here is UDD's capacity.
CVAE_WEIGHT=0.1
CVAE_BETA=1.0
CVAE_GAMMA=0.1
CVAE_LATENT=64
CVAE_HIDDEN=256
CVAE_JOINT_DROP_PET_PROB=0.3
CVAE_JOINT_DROP_MRI_PROB=0.3

# Grid search axes: model capacity.
DIMS=(16 32 64)
DEPTHS=(1 2)
NUM_TOKENS_LIST=(1 4)

# All three datasets, Multiclass only. Configs are selected on the 5-fold mean
# val_accuracy, never a single fold — the previous grid selected on fold0 alone
# and its val-best config (dropout 0.5) turned out to be its test-worst.
DATASETS=("adni" "oasis" "aibl")
LABEL_MODE="Multiclass"
FOLDS=(0 1 2 3 4)
N_SPLITS=5

MODALITIES="clinical,mri,pet"
MODALITY_NAME="clinical_mri_pet"

for DATASET in "${DATASETS[@]}"; do

  if [ "$DATASET" = "adni" ]; then
    DATASET_ARGS="--data_dir /app/adni_pet_clinical_aseg_package"
  elif [ "$DATASET" = "oasis" ]; then
    DATASET_ARGS="--data_dir /app/oasis_pet_clinical_aseg_package"
  else
    DATASET_ARGS="--data_dir /app/aibl_pet_clinical_aseg_package"
  fi

  for DIM in "${DIMS[@]}"; do
  for DEPTH in "${DEPTHS[@]}"; do
  for NUM_TOKENS in "${NUM_TOKENS_LIST[@]}"; do
  for FOLD in "${FOLDS[@]}"; do

    RUN_NAME="v7joint_${DATASET}_label${LABEL_MODE}_${MODALITY_NAME}_dim${DIM}_depth${DEPTH}_heads${HEADS}_tok${NUM_TOKENS}_lr${LR}_bs${BS}_wd${WEIGHT_DECAY}_drop${DROPOUT}_seed${SEED}_fold${FOLD}"
    OUT_DIR="${BASE_OUT}/${RUN_NAME}"

    if [ -f "${OUT_DIR}/training_history.csv" ]; then
      echo "[SKIP] ${DATASET} | dim=${DIM} depth=${DEPTH} tok=${NUM_TOKENS} | fold${FOLD}"
    else
      echo "============================================================"
      echo "[RUN] ${DATASET} | dim=${DIM} depth=${DEPTH} tok=${NUM_TOKENS} | fold${FOLD}"
      echo "Output: ${OUT_DIR}"
      echo "============================================================"

      $PYTHON $TRAIN_SCRIPT \
        --dataset $DATASET \
        $DATASET_ARGS \
        --modalities $MODALITIES \
        --label_mode $LABEL_MODE \
        --epochs $EPOCHS \
        --early_stop_patience $EARLY_STOP_PATIENCE \
        --batch_size $BS \
        --lr $LR \
        --weight_decay $WEIGHT_DECAY \
        --seed $SEED \
        --dim $DIM \
        --depth $DEPTH \
        --heads $HEADS \
        --num_tokens $NUM_TOKENS \
        --dropout_rate $DROPOUT \
        --attention_dropout $DROPOUT \
        --lambda_epochs $LAMBDA_EPOCHS \
        --normalize \
        --n_splits $N_SPLITS \
        --fold $FOLD \
        --use_cvae \
        --cvae_joint_training \
        --cvae_weight $CVAE_WEIGHT \
        --cvae_beta $CVAE_BETA \
        --cvae_gamma $CVAE_GAMMA \
        --cvae_latent_dim $CVAE_LATENT \
        --cvae_hidden_dim $CVAE_HIDDEN \
        --cvae_joint_drop_pet_prob $CVAE_JOINT_DROP_PET_PROB \
        --cvae_joint_drop_mri_prob $CVAE_JOINT_DROP_MRI_PROB \
        --output_dir $OUT_DIR
    fi

  done  # FOLD
  done  # NUM_TOKENS
  done  # DEPTH
  done  # DIM
done    # DATASET
