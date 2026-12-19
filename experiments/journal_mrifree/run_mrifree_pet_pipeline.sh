#!/bin/bash
# Full thesis pipeline on the MRI-free PET packages ($GUIDE_PACKAGES/<cohort>_notracer,
# built by data_processing/build_mrifree_packages.py; paths from guide_code/paths.sh), modelled on run_rerun_aibl_aseg.sh.
# Cohorts: ADNI (GO+2+3+4 merged), AIBL, NACC, OASIS. No tracer one-hot, no class weights (same method as the thesis).
#   1. GUIDE (v7 joint), same hyperparameters as run_trainjoint.sh, 4 tasks x 5 folds
#   2. Acquisition gates v2 for every GUIDE checkpoint (no SVM auditors: not used in the thesis)
#   3. The eight deep-learning baselines of the thesis, default hyperparameters
#   4. Inference-only: gate sweep (gate + CVAE fill) and missing-modality CVAE/zero/mask ablation
# Everything goes under $GUIDE_RUNS/mrifree_pet/. Every step skips finished work, so the
# script can simply be started again.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f paths.sh ]; do cd ..; done; pwd)/paths.sh"
cd $GUIDE_ROOT
PY=$GUIDE_PYTHON
FLOW=$GUIDE_TRAINING
ROOT=$GUIDE_RUNS/mrifree_pet
CKPT=$ROOT/checkpoints_v7_cvae_joint
GATES=$ROOT/components/gates_v2_v7joint_mrifree
BASE=$ROOT/baselines
RESULTS=$ROOT/results
LOG=$ROOT/logs
PARALLEL=${PARALLEL:-4}
COHORTS=(${COHORTS_LIST:-adni aibl nacc oasis})  # e.g. COHORTS_LIST="aibl nacc"
LABEL_MODES=(Multiclass Binary_AD Binary_MCI Binary_MCI_AD)
FOLDS=(0 1 2 3 4)
TAG="clinical_mri_pet_dim64_depth2_heads4_tok1_lr0.00005_bs32_drop0.2_seed42"
mkdir -p $CKPT $GATES $BASE $RESULTS $LOG
FAILED=$LOG/FAILED.txt; : > $FAILED
fail() { echo "!!! FAILED: $*" | tee -a $FAILED; }
data_dir() { echo "$GUIDE_PACKAGES/$1_notracer"; }
echo "Started: $(date)"

# ---- 1 + 3. GUIDE and the eight baselines, one shared job pool -------------------------------
JOBS=$(mktemp)
for DS in "${COHORTS[@]}"; do for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do
  RUN="v7joint_mrifree_${DS}_label${LM}_${TAG}_fold${F}"
  [ -f "$CKPT/$RUN/training_history.csv" ] && continue
  echo "mkdir -p $CKPT/$RUN && $PY $GUIDE_TRAINING/train_v7.py --dataset table --data_dir $(data_dir $DS) --modalities clinical,mri,pet --label_mode $LM --epochs 500 --batch_size 32 --lr 0.00005 --weight_decay 0.00001 --seed 42 --dim 64 --depth 2 --heads 4 --num_tokens 1 --dropout_rate 0.2 --attention_dropout 0.2 --lambda_epochs 50 --normalize --n_splits 5 --fold $F --use_cvae --cvae_joint_training --cvae_weight 0.1 --cvae_beta 1.0 --cvae_gamma 0.1 --cvae_latent_dim 64 --cvae_hidden_dim 256 --cvae_joint_drop_pet_prob 0.3 --cvae_joint_drop_mri_prob 0.3 --output_dir $CKPT/$RUN > $CKPT/$RUN/train.log 2>&1 && echo '[DONE] GUIDE $DS $LM fold$F' || echo '!!! FAILED: GUIDE $DS $LM fold$F' | tee -a $FAILED" >> $JOBS
done; done; done

declare -A S=([mlp]=MLP/train_mlp.py [resnet]=ResNet/train_resnet.py [snn]=SNN/train_snn.py
  [tabnet]=TabNet/train_tabnet.py [edl_referral]=EDLReferral/train_edl_referral.py
  [three_mt]=ThreeMT/train_three_mt.py [mmformer]=MMFormer/train_mmformer.py
  [qiu_fusion]=QiuFusion/train_qiu_fusion.py)
for M in mlp resnet snn tabnet edl_referral three_mt mmformer qiu_fusion; do
  for DS in "${COHORTS[@]}"; do for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do
    OUT=$BASE/$M/$DS
    ex=$(find $OUT -maxdepth 1 -type d -name "*_table_label${LM}_clinical*_fold${F}" 2>/dev/null)
    [ -n "$ex" ] && [ -f "$ex/results.json" ] && continue
    mkdir -p $OUT
    echo "$PY $GUIDE_BASELINES/${S[$M]} --dataset table --data_dir $(data_dir $DS) --label_mode $LM --fold $F --output_dir $OUT >> $LOG/baseline_${M}_${DS}.log 2>&1 && echo '[DONE] $M $DS $LM fold$F' || echo '!!! FAILED: $M $DS $LM fold$F' | tee -a $FAILED" >> $JOBS
  done; done; done
done
echo "[1+3] jobs to run: $(wc -l < $JOBS)"
xargs -d "\n" -P "$PARALLEL" -I{} bash -c "{}" < $JOBS
rm -f $JOBS
echo "[1+3] GUIDE and baselines done $(date +%H:%M)"

# ---- 2. Acquisition gates (v2) -----------------------------------------------------------------
for DS in "${COHORTS[@]}"; do for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do
  RUN="v7joint_mrifree_${DS}_label${LM}_${TAG}_fold${F}"
  [ -f "$CKPT/$RUN/best_model.pt" ] || { fail "no checkpoint for gates: $RUN"; continue; }
  [ -f "$GATES/gate_mri2pet_v2_${RUN}.pt" ] && continue
  $PY $FLOW/train_gate_v2.py --ckpt_dir $CKPT/$RUN --output_dir $GATES >> $LOG/2_gates.log 2>&1 \
    || fail "gate $RUN"
done; done; done
echo "[2] gates done $(date +%H:%M)"

# ---- 4. Inference-only evaluations -------------------------------------------------------------
cd $FLOW
$PY run_gate_sweep_cave_fill.py --family v7joint_mrifree --datasets "${COHORTS[@]}" --tag mrifree \
  --out_dir $RESULTS >> $LOG/4_gate_sweep.log 2>&1 || fail "gate sweep"
$PY run_missing_modality_cave_fill.py --family v7joint_mrifree --datasets "${COHORTS[@]}" --tag mrifree \
  --out_dir $RESULTS >> $LOG/4_missing_cave.log 2>&1 || fail "missing-modality CVAE/zero/mask"
echo "Finished: $(date)"
[ -s $FAILED ] && echo "FAILURES: $(wc -l < $FAILED)" || echo "ALL OK"
