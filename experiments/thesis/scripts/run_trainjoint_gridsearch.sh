#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/training_framework/main_model/train_v7.py
BASE_OUT=/app/training_log/checkpoints_v7_gridsearch_wd_dropout

EPOCHS=500
BS=32
LR=0.00005
SEED=42

# UDD architecture — dim/depth/heads/tokens fixed, same as run_trainjoint.sh.
DIM=64
DEPTH=2
HEADS=4
NUM_TOKENS=1
LAMBDA_EPOCHS=50

# CVAE hyperparameters — unchanged from run_trainjoint.sh.
CVAE_WEIGHT=0.1
CVAE_BETA=1.0
CVAE_GAMMA=0.1
CVAE_LATENT=64
CVAE_HIDDEN=256
CVAE_JOINT_DROP_PET_PROB=0.3
CVAE_JOINT_DROP_MRI_PROB=0.3

# Grid search axes. DROPOUT sets both dropout_rate and attention_dropout
# together (dropout_rate also feeds the CVAE's internal dropout via
# train_v7.py, so this one knob raises dropout everywhere the CLI exposes it).
WEIGHT_DECAYS=(1e-5 1e-4 5e-4 1e-3)
DROPOUTS=(0.2 0.3 0.4 0.5)

# Fixed to the exact task where overfitting was observed: adni / Multiclass / fold0.
DATASET="adni"
DATASET_ARGS="--data_dir /app/adni_pet_clinical_aseg_package"
LABEL_MODE="Multiclass"
FOLD=0
N_SPLITS=5

MODALITIES="clinical,mri,pet"
MODALITY_NAME="clinical_mri_pet"

for WEIGHT_DECAY in "${WEIGHT_DECAYS[@]}"; do
for DROPOUT in "${DROPOUTS[@]}"; do

  RUN_NAME="v7joint_${DATASET}_label${LABEL_MODE}_${MODALITY_NAME}_dim${DIM}_depth${DEPTH}_heads${HEADS}_tok${NUM_TOKENS}_lr${LR}_bs${BS}_wd${WEIGHT_DECAY}_drop${DROPOUT}_seed${SEED}_fold${FOLD}"
  OUT_DIR="${BASE_OUT}/${RUN_NAME}"

  if [ -f "${OUT_DIR}/training_history.csv" ]; then
    echo "[SKIP] wd=${WEIGHT_DECAY} | dropout=${DROPOUT}"
  else
    echo "============================================================"
    echo "[RUN] wd=${WEIGHT_DECAY} | dropout=${DROPOUT}"
    echo "Output: ${OUT_DIR}"
    echo "============================================================"

    $PYTHON $TRAIN_SCRIPT \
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

done  # DROPOUT
done  # WEIGHT_DECAY
