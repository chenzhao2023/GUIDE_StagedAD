#!/bin/bash
# Tracer one-hot test on the MRI-free PET packages ($GUIDE_PACKAGES, built by
# data_processing/build_mrifree_packages.py). Same GUIDE (v7 joint) settings as run_trainjoint.sh;
# the only difference between the two variants is whether the PET block carries TRACER_* one-hot.
#   onehot   : --data_dir $GUIDE_PACKAGES/<cohort>
#   notracer : --data_dir $GUIDE_PACKAGES/<cohort>_notracer
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f paths.sh ]; do cd ..; done; pwd)/paths.sh"
cd $GUIDE_ROOT

PYTHON=$GUIDE_PYTHON
TRAIN_SCRIPT=$GUIDE_TRAINING/train_v7.py
BASE_OUT=$GUIDE_RUNS/mrifree_pet/tracer_onehot_test
PARALLEL=${PARALLEL:-3}

EPOCHS=500; BS=32; LR=0.00005; WEIGHT_DECAY=0.00001; SEED=42
DIM=64; DEPTH=2; HEADS=4; NUM_TOKENS=1; DROPOUT_RATE=0.2; ATTENTION_DROPOUT=0.2; LAMBDA_EPOCHS=50
CVAE_WEIGHT=0.1; CVAE_BETA=1.0; CVAE_GAMMA=0.1; CVAE_LATENT=64; CVAE_HIDDEN=256
CVAE_JOINT_DROP_PET_PROB=0.3; CVAE_JOINT_DROP_MRI_PROB=0.3
MODALITIES="clinical,mri,pet"; MODALITY_NAME="clinical_mri_pet"
N_SPLITS=5

JOBS=$(mktemp)
for VARIANT in onehot notracer; do
for DATASET in aibl nacc oasis; do
for LABEL_MODE in Multiclass Binary_AD Binary_MCI; do
for FOLD in 0 1 2 3 4; do
  if [ "$VARIANT" = "onehot" ]; then DATA_DIR=$GUIDE_PACKAGES/${DATASET}; else DATA_DIR=$GUIDE_PACKAGES/${DATASET}_notracer; fi
  RUN_NAME="v7joint_mrifree_${DATASET}_label${LABEL_MODE}_${MODALITY_NAME}_dim${DIM}_depth${DEPTH}_heads${HEADS}_tok${NUM_TOKENS}_lr${LR}_bs${BS}_drop${DROPOUT_RATE}_seed${SEED}_fold${FOLD}"
  OUT_DIR="${BASE_OUT}/${VARIANT}/${RUN_NAME}"
  [ -f "${OUT_DIR}/training_history.csv" ] && continue
  echo "mkdir -p ${OUT_DIR} && $PYTHON $TRAIN_SCRIPT --dataset table --data_dir ${DATA_DIR} --modalities $MODALITIES --label_mode $LABEL_MODE --epochs $EPOCHS --batch_size $BS --lr $LR --weight_decay $WEIGHT_DECAY --seed $SEED --dim $DIM --depth $DEPTH --heads $HEADS --num_tokens $NUM_TOKENS --dropout_rate $DROPOUT_RATE --attention_dropout $ATTENTION_DROPOUT --lambda_epochs $LAMBDA_EPOCHS --normalize --n_splits $N_SPLITS --fold $FOLD --use_cvae --cvae_joint_training --cvae_weight $CVAE_WEIGHT --cvae_beta $CVAE_BETA --cvae_gamma $CVAE_GAMMA --cvae_latent_dim $CVAE_LATENT --cvae_hidden_dim $CVAE_HIDDEN --cvae_joint_drop_pet_prob $CVAE_JOINT_DROP_PET_PROB --cvae_joint_drop_mri_prob $CVAE_JOINT_DROP_MRI_PROB --output_dir ${OUT_DIR} > ${OUT_DIR}/train.log 2>&1 && echo [DONE] ${VARIANT} ${DATASET} ${LABEL_MODE} fold${FOLD}" >> "$JOBS"
done; done; done; done

echo "jobs to run: $(wc -l < "$JOBS")"
xargs -P "$PARALLEL" -I{} bash -c "{}" < "$JOBS"
rm -f "$JOBS"
echo "ALL DONE"
