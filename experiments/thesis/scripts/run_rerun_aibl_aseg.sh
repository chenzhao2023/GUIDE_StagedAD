#!/bin/bash
# Re-run everything in the paper that depends on the AIBL MRI input, after switching AIBL MRI from
# pyradiomics region features (mri_pkl, 12,320 dims) to FreeSurfer 7.4.1 aseg.stats (335 dims,
# same as ADNI). Superseded runs were moved to /app/training_log/_archive_aibl_radiomics_mri/.
# Every step skips work that already has results, so the script can simply be started again.
cd /app
PY=/app/.venv/bin/python
FLOW=/app/training_framework/final_flow
D="--data_dir /app/aibl_pet_clinical_aseg_package"
LABEL_MODES=(Multiclass Binary_AD Binary_MCI Binary_MCI_AD)
FOLDS=(0 1 2 3 4)
LOG=/app/training_log/_grid_logs/rerun_aibl_aseg
mkdir -p $LOG
FAILED=$LOG/FAILED.txt; : > $FAILED
fail() { echo "!!! FAILED: $*" | tee -a $FAILED; }
TAG="clinical_mri_pet_dim64_depth2_heads4_tok1_lr0.00005_bs32_drop0.2_seed42"
CKPT=/app/training_log/checkpoints_v7_cvae_joint
echo "Started: $(date)"

# ---- 1. EviGate (v7-Joint), same hyperparameters as run_trainjoint.sh --------------------------
for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do
  RUN="v7joint_aibl_label${LM}_${TAG}_fold${F}"
  [ -f "$CKPT/$RUN/training_history.csv" ] && continue
  echo "[1 EviGate] $LM fold$F $(date +%H:%M)"
  $PY training_framework/main_model/train_v7.py --dataset aibl $D --modalities clinical,mri,pet \
    --label_mode $LM --epochs 500 --batch_size 32 --lr 0.00005 --weight_decay 0.00001 --seed 42 \
    --dim 64 --depth 2 --heads 4 --num_tokens 1 --dropout_rate 0.2 --attention_dropout 0.2 \
    --lambda_epochs 50 --normalize --n_splits 5 --fold $F --use_cvae --cvae_joint_training \
    --cvae_weight 0.1 --cvae_beta 1.0 --cvae_gamma 0.1 --cvae_latent_dim 64 --cvae_hidden_dim 256 \
    --cvae_joint_drop_pet_prob 0.3 --cvae_joint_drop_mri_prob 0.3 --output_dir $CKPT/$RUN \
    >> $LOG/1_evigate.log 2>&1 || fail "EviGate $LM fold$F"
done; done

# ---- 2. Acquisition gates (v2) and SVM auditors for the new checkpoints -----------------------
for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do
  RUN="v7joint_aibl_label${LM}_${TAG}_fold${F}"
  [ -f "$CKPT/$RUN/best_model.pt" ] || { fail "no checkpoint for gates: $RUN"; continue; }
  if [ ! -f "$FLOW/components/gates_v2_v7joint/gate_mri2pet_v2_${RUN}.pt" ]; then
    $PY $FLOW/train_gate_v2.py --ckpt_dir $CKPT/$RUN --output_dir $FLOW/components/gates_v2_v7joint \
      >> $LOG/2_gates.log 2>&1 || fail "gate $RUN"
  fi
  if [ ! -f "$FLOW/components/svm_auditors_v7joint/svm_${RUN}.pkl" ]; then
    $PY training_framework/svm/train_svm_auditor.py --ckpt_dir $CKPT/$RUN \
      --output_dir $FLOW/components/svm_auditors_v7joint >> $LOG/2_auditors.log 2>&1 || fail "auditor $RUN"
  fi
done; done
echo "[2] gates and auditors done $(date +%H:%M)"

# ---- 3. The eight deep-learning baselines of the paper ----------------------------------------
declare -A S=([mlp]=MLP/train_mlp.py [resnet]=ResNet/train_resnet.py [snn]=SNN/train_snn.py
  [tabnet]=TabNet/train_tabnet.py [edl_referral]=EDLReferral/train_edl_referral.py
  [three_mt]=ThreeMT/train_three_mt.py [mmformer]=MMFormer/train_mmformer.py
  [qiu_fusion]=QiuFusion/train_qiu_fusion.py)
for M in mlp resnet snn tabnet edl_referral three_mt mmformer qiu_fusion; do
  for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do
    ex=$(find /app/training_log/$M -maxdepth 1 -type d -name "*_aibl_label${LM}_*_fold${F}" 2>/dev/null)
    [ -n "$ex" ] && [ -f "$ex/results.json" ] && continue
    $PY /app/model/${S[$M]} --dataset aibl $D --label_mode $LM --fold $F \
      >> $LOG/3_baselines_$M.log 2>&1 || fail "$M $LM fold$F"
  done; done
  echo "[3 baselines] $M done $(date +%H:%M)"
done

# ---- 4. Classical models that see MRI (all modalities, clinical+MRI) for Section 4.4 -----------
for LM in "${LABEL_MODES[@]}"; do for F in "${FOLDS[@]}"; do for MODS in clinical,mri,pet clinical,mri; do
  for M in svm random_forest logistic_regression knn; do
    case $M in
      svm) OUT=/app/training_log/svm_baseline; HP="--svm_kernel rbf --svm_c 1.0 --svm_gamma scale" ;;
      random_forest) OUT=/app/training_log/random_forest; HP="--rf_n_estimators 300 --rf_max_depth 10 --rf_min_samples_leaf 1" ;;
      logistic_regression) OUT=/app/training_log/logistic_regression; HP="--lr_c 1.0 --lr_max_iter 2000" ;;
      knn) OUT=/app/training_log/knn; HP="--knn_n_neighbors 5 --knn_weights uniform" ;;
    esac
    $PY /app/model/ClassicalML/train_classical.py --model_type $M --dataset aibl $D --label_mode $LM \
      --modalities $MODS $HP --normalize --n_splits 5 --fold $F --seed 42 --output_dir $OUT \
      >> $LOG/4_classical.log 2>&1 || fail "$M $LM $MODS fold$F"
  done
  $PY /app/model/XGBoost/train_xgboost.py --dataset aibl $D --label_mode $LM --modalities $MODS \
    --normalize --n_splits 5 --fold $F --seed 42 --output_dir /app/training_log/xgboost \
    >> $LOG/4_classical.log 2>&1 || fail "xgboost $LM $MODS fold$F"
done; done; done
echo "[4] classical done $(date +%H:%M)"

# ---- 5. Inference-only evaluations, then merge into the shared result CSVs ---------------------
cd $FLOW
$PY run_gate_sweep_cave_fill.py --family v7joint --datasets aibl --tag aibl_aseg \
  >> $LOG/5_gate_sweep.log 2>&1 || fail "gate sweep"
$PY run_missing_modality_cave_fill.py --family v7joint --datasets aibl --tag v7joint_aibl_aseg \
  >> $LOG/5_missing_cave.log 2>&1 || fail "missing-modality CAVE/zero/mask"
$PY missing_modality_eval.py --families v7joint --datasets aibl \
  --out $FLOW/results/v2/missing_modality_aibl_aseg.csv >> $LOG/5_missing_eval.log 2>&1 || fail "missing_modality_eval"
if [ ! -s $FAILED ]; then
  $PY merge_aibl_aseg_results.py >> $LOG/6_merge.log 2>&1 || fail "merge"
  $PY /app/article_source/figures/tools/make_appendix_longtable.py >> $LOG/6_merge.log 2>&1 || fail "appendix table"
else
  echo "Skipping merge because earlier steps failed; see $FAILED"
fi
echo "Finished: $(date)"
[ -s $FAILED ] && echo "FAILURES: $(wc -l < $FAILED)" || echo "ALL OK"
