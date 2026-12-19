#!/usr/bin/env bash
# Train SVMAuditor for fold0 of all 6 dataset/label-mode combinations.
# Output: /app/training_log/svm/svm_<ckpt_dir_name>.pkl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT_ROOT="/app/training_log/checkpoints_models_norm_fold"
OUTPUT_DIR="/app/training_log/svm"
N_MC=10
MODALITIES="mri,pet"
DEVICE="${DEVICE:-cpu}"   # override: DEVICE=cuda bash run_train_svm.sh

FOLD0_DIRS=(
    "v2_adni_labelBinary_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42_fold0"
    "v2_adni_labelMulticlass_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42_fold0"
    "v2_aibl_labelBinary_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42_fold0"
    "v2_aibl_labelMulticlass_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42_fold0"
    "v2_oasis_labelBinary_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42_fold0"
    "v2_oasis_labelMulticlass_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42_fold0"
)

echo "=============================="
echo "SVM Auditor training — 6 folds"
echo "Output dir : ${OUTPUT_DIR}"
echo "Device     : ${DEVICE}"
echo "=============================="

TOTAL=${#FOLD0_DIRS[@]}
for i in "${!FOLD0_DIRS[@]}"; do
    DIR="${FOLD0_DIRS[$i]}"
    echo ""
    echo "[${i+1}/${TOTAL}] ${DIR}"
    python "${SCRIPT_DIR}/train_svm_auditor.py" \
        --ckpt_dir  "${CKPT_ROOT}/${DIR}" \
        --output_dir "${OUTPUT_DIR}" \
        --n_mc      "${N_MC}" \
        --modalities "${MODALITIES}" \
        --device    "${DEVICE}"
done

echo ""
echo "=============================="
echo "Done. Saved PKLs:"
ls -lh "${OUTPUT_DIR}"/svm_*.pkl 2>/dev/null || echo "  (none found — check errors above)"
echo "=============================="
