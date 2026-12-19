#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/training_framework/main_model/train_v7.py
BASE_OUT=/app/training_log/pca_ablation

# Does replacing PET and MRI with their principal components help?
#
# Motivation: both blocks are heavily redundant. PET's 708 columns hold 95% of their
# variance in 45-100 components; AIBL's 12320 MRI columns need only 209. AIBL is the
# extreme case at 13102 features against 311 training rows (42x), the regime where a
# linear projection learned from scratch has little to work with.
#
# PCA is fitted on the training split only (see _pca_reduce_inplace in dataloader.py) and
# runs after normalisation, so components are computed on standardised features. Clinical
# features are left untouched: only 22-37 columns, individually interpretable, and paired
# with a binary missing-mask that components would smear.
#
# Everything except --pca_variance matches run_trainjoint.sh, so the "none" arm is directly
# comparable to the existing v7joint checkpoints.
PCA_SETTINGS=("none" "0.90" "0.95" "0.99")

DATASETS=("adni" "oasis" "aibl")
LABEL_MODE="Multiclass"
FOLDS=(0 1 2 3 4)
N_SPLITS=5

EPOCHS=500
EARLY_STOP_PATIENCE=100
SEED=42
DIM=64
DEPTH=2
HEADS=4
NUM_TOKENS=1
LR=0.00005
BS=32
DROPOUT=0.2
WEIGHT_DECAY=1e-5
LAMBDA_EPOCHS=50

CVAE_WEIGHT=0.1
CVAE_BETA=1.0
CVAE_GAMMA=0.1
CVAE_LATENT=64
CVAE_HIDDEN=256
CVAE_DROP=0.3

MODALITIES="clinical,mri,pet"

TOTAL=$(( ${#PCA_SETTINGS[@]} * ${#DATASETS[@]} * ${#FOLDS[@]} ))
echo "Planned: ${#PCA_SETTINGS[@]} PCA settings x ${#DATASETS[@]} datasets x ${#FOLDS[@]} folds = ${TOTAL} runs"
echo "Started: $(date)"
DONE=0

for PCA in "${PCA_SETTINGS[@]}"; do
  if [ "$PCA" = "none" ]; then
    PCA_ARGS=""
    PCA_TAG="none"
  else
    PCA_ARGS="--pca_variance $PCA"
    PCA_TAG="$PCA"
  fi

  for DATASET in "${DATASETS[@]}"; do
    DATASET_ARGS="--data_dir /app/${DATASET}_pet_clinical_aseg_package"

    for FOLD in "${FOLDS[@]}"; do
      RUN_NAME="pca${PCA_TAG}_${DATASET}_fold${FOLD}"
      OUT_DIR="${BASE_OUT}/${RUN_NAME}"
      DONE=$(( DONE + 1 ))

      if [ -f "${OUT_DIR}/results.json" ]; then
        echo "[SKIP ${DONE}/${TOTAL}] ${RUN_NAME}"
        continue
      fi

      echo "============================================================"
      echo "[RUN ${DONE}/${TOTAL}] ${RUN_NAME}  $(date +%H:%M:%S)"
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
        $PCA_ARGS \
        --n_splits $N_SPLITS \
        --fold $FOLD \
        --use_cvae \
        --cvae_joint_training \
        --cvae_weight $CVAE_WEIGHT \
        --cvae_beta $CVAE_BETA \
        --cvae_gamma $CVAE_GAMMA \
        --cvae_latent_dim $CVAE_LATENT \
        --cvae_hidden_dim $CVAE_HIDDEN \
        --cvae_joint_drop_pet_prob $CVAE_DROP \
        --cvae_joint_drop_mri_prob $CVAE_DROP \
        --discard_checkpoint \
        --output_dir $OUT_DIR

    done
  done
done

echo "============================================================"
echo "Finished: $(date)"
