#!/bin/bash
set -e

cd /app

PYTHON=/app/.venv/bin/python
TRAIN_SCRIPT=/app/training_framework/main_model/train_v7.py
BASE_OUT=/app/training_log/grid_search_udd
DESIGN=${BASE_OUT}/lhs_design.csv

# Hyperparameter sensitivity study: which of 13 axes actually move the model?
# The design matrix is generated separately by make_lhs_design.py and read here, so
# the study is reproducible and the analysis notebook knows the full intended design
# even when only a prefix has finished.
#
# Lower N_CONFIGS to stop early — configurations are visited in design order, which
# is itself random, so any prefix remains a valid (if smaller) random sample.
N_CONFIGS=250

DATASETS=("adni" "oasis" "aibl")
LABEL_MODE="Multiclass"
FOLDS=(0 1 2 3 4)
N_SPLITS=5

SEED=42
EPOCHS=500
EARLY_STOP_PATIENCE=100
HEADS=4
CVAE_HIDDEN=256

MODALITIES="clinical,mri,pet"

if [ ! -f "$DESIGN" ]; then
  echo "Design matrix not found: $DESIGN"
  echo "Run: $PYTHON /app/training_framework/main_model/make_lhs_design.py"
  exit 1
fi

TOTAL=$(( N_CONFIGS * ${#DATASETS[@]} * ${#FOLDS[@]} ))
echo "Design: $DESIGN"
echo "Planned: ${N_CONFIGS} configs x ${#DATASETS[@]} datasets x ${#FOLDS[@]} folds = ${TOTAL} runs"
echo "Started: $(date)"

DONE=0

# tail -n +2 skips the header. Field order must match make_lhs_design.py's AXIS_ORDER.
while IFS=, read -r CONFIG_ID DIM DEPTH NUM_TOKENS BATCH_SIZE LAMBDA_EPOCHS \
                    CVAE_LATENT LR WEIGHT_DECAY DROPOUT \
                    CVAE_WEIGHT CVAE_BETA CVAE_GAMMA CVAE_DROP_PROB; do

  if [ "$CONFIG_ID" -ge "$N_CONFIGS" ]; then
    continue
  fi

  CFG=$(printf "cfg%03d" "$CONFIG_ID")

  for DATASET in "${DATASETS[@]}"; do

    if [ "$DATASET" = "adni" ]; then
      DATASET_ARGS="--data_dir /app/adni_pet_clinical_aseg_package"
    elif [ "$DATASET" = "oasis" ]; then
      DATASET_ARGS="--data_dir /app/oasis_pet_clinical_aseg_package"
    else
      DATASET_ARGS="--data_dir /app/aibl_pet_clinical_aseg_package"
    fi

    for FOLD in "${FOLDS[@]}"; do

      # 13 axes will not fit in a directory name, so runs are keyed by config_id and
      # joined back to lhs_design.csv during analysis. This deliberately departs from
      # the fully-descriptive naming used by the earlier grids.
      RUN_NAME="${CFG}_${DATASET}_fold${FOLD}"
      OUT_DIR="${BASE_OUT}/${RUN_NAME}"
      DONE=$(( DONE + 1 ))

      if [ -f "${OUT_DIR}/results.json" ]; then
        echo "[SKIP ${DONE}/${TOTAL}] ${RUN_NAME}"
        continue
      fi

      echo "============================================================"
      echo "[RUN ${DONE}/${TOTAL}] ${RUN_NAME}  $(date +%H:%M:%S)"
      echo "  dim=${DIM} depth=${DEPTH} tok=${NUM_TOKENS} bs=${BATCH_SIZE} lambda=${LAMBDA_EPOCHS}"
      echo "  lr=${LR} wd=${WEIGHT_DECAY} drop=${DROPOUT}"
      echo "  cvae: w=${CVAE_WEIGHT} beta=${CVAE_BETA} gamma=${CVAE_GAMMA} latent=${CVAE_LATENT} drop=${CVAE_DROP_PROB}"
      echo "============================================================"

      $PYTHON $TRAIN_SCRIPT \
        --dataset $DATASET \
        $DATASET_ARGS \
        --modalities $MODALITIES \
        --label_mode $LABEL_MODE \
        --epochs $EPOCHS \
        --early_stop_patience $EARLY_STOP_PATIENCE \
        --batch_size $BATCH_SIZE \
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
        --cvae_joint_drop_pet_prob $CVAE_DROP_PROB \
        --cvae_joint_drop_mri_prob $CVAE_DROP_PROB \
        --discard_checkpoint \
        --output_dir $OUT_DIR

    done  # FOLD
  done    # DATASET
done < <(tail -n +2 "$DESIGN")

echo "============================================================"
echo "Finished: $(date)"
