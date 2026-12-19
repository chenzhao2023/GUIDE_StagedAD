#!/bin/bash
set -e
cd /app
PYTHON=/app/.venv/bin/python
FLOW=/app/training_framework/final_flow

# Refit the acquisition gates with the corrected label and the richer feature set (gate_v2.py).
# The SVM auditors are NOT retrained — their input I = [Delta(x), S_var, self_conf,
# neighbor_conf] is unchanged, so the 120 existing ones are reused as-is.
# v1 gates in components/gates_{tk1,v7joint}/ are left in place for comparison.
FAMILIES=("tk1" "v7joint")
DATASETS=("adni" "oasis" "aibl")
LABEL_MODES=("Multiclass" "Binary_AD" "Binary_MCI" "Binary_MCI_AD")
FOLDS=(0 1 2 3 4)
TAG="clinical_mri_pet_dim64_depth2_heads4_tok1_lr0.00005_bs32_drop0.2_seed42"

declare -A CKPT_ROOT=(
  [tk1]="/app/training_log/checkpoints_binary_model_v3_norm_fold_tk1"
  [v7joint]="/app/training_log/checkpoints_v7_cvae_joint"
)
declare -A PREFIX=([tk1]="v3" [v7joint]="v7joint")

TOTAL=$(( ${#FAMILIES[@]} * ${#DATASETS[@]} * ${#LABEL_MODES[@]} * ${#FOLDS[@]} ))
echo "Planned: ${TOTAL} combinations (two v2 gates each)"
echo "Started: $(date)"
DONE=0

for FAMILY in "${FAMILIES[@]}"; do
  OUT="${FLOW}/components/gates_v2_${FAMILY}"
  mkdir -p "$OUT"
  for DATASET in "${DATASETS[@]}"; do
  for LABEL_MODE in "${LABEL_MODES[@]}"; do
  for FOLD in "${FOLDS[@]}"; do
    RUN="${PREFIX[$FAMILY]}_${DATASET}_label${LABEL_MODE}_${TAG}_fold${FOLD}"
    CKPT="${CKPT_ROOT[$FAMILY]}/${RUN}"
    DONE=$(( DONE + 1 ))
    if [ ! -f "${CKPT}/best_model.pt" ]; then
      echo "[MISSING ${DONE}/${TOTAL}] ${RUN}"; continue
    fi
    if [ -f "${OUT}/gate_clin2mri_v2_${RUN}.pt" ] && [ -f "${OUT}/gate_mri2pet_v2_${RUN}.pt" ]; then
      echo "[SKIP ${DONE}/${TOTAL}] ${FAMILY}/${DATASET}/${LABEL_MODE}/fold${FOLD}"; continue
    fi
    echo "[RUN ${DONE}/${TOTAL}] ${FAMILY}/${DATASET}/${LABEL_MODE}/fold${FOLD}  $(date +%H:%M:%S)"
    $PYTHON $FLOW/train_gate_v2.py --ckpt_dir "$CKPT" --output_dir "$OUT"
  done; done; done
done
echo "Finished: $(date)"
echo "gates_v2_tk1: $(ls ${FLOW}/components/gates_v2_tk1 2>/dev/null|wc -l)  gates_v2_v7joint: $(ls ${FLOW}/components/gates_v2_v7joint 2>/dev/null|wc -l)"
