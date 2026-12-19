#!/bin/bash
# AD vs MCI (Binary_MCI_AD) for the eight DL baselines of the main comparison table.
# Same scripts, default hyperparameters, splits and output dirs as the other three tasks.
PY=/app/.venv/bin/python
declare -A S=(
  [mlp]=/app/model/MLP/train_mlp.py [resnet]=/app/model/ResNet/train_resnet.py
  [snn]=/app/model/SNN/train_snn.py [tabnet]=/app/model/TabNet/train_tabnet.py
  [edl_referral]=/app/model/EDLReferral/train_edl_referral.py [three_mt]=/app/model/ThreeMT/train_three_mt.py
  [mmformer]=/app/model/MMFormer/train_mmformer.py [qiu_fusion]=/app/model/QiuFusion/train_qiu_fusion.py)
declare -A D=([adni]="" [oasis]="--data_dir /app/oasis_pet_clinical_aseg_package" [aibl]="--data_dir /app/aibl_pet_clinical_aseg_package")
lm=Binary_MCI_AD
for m in mlp resnet snn tabnet edl_referral three_mt mmformer qiu_fusion; do
  for ds in adni oasis aibl; do for f in 0 1 2 3 4; do
    existing=$(find /app/training_log/$m -maxdepth 1 -type d -name "*_${ds}_label${lm}_*_fold${f}" 2>/dev/null)
    if [ -n "$existing" ] && [ -f "$existing/results.json" ]; then echo "skip $m $ds $f"; continue; fi
    echo "=== $m | $ds | $lm | fold $f ==="
    $PY ${S[$m]} --dataset $ds --label_mode $lm --fold $f ${D[$ds]} >> /app/training_log/_grid_logs/${m}_mci_ad.log 2>&1 \
      || echo "!!! FAILED: $m $ds $lm $f"
  done; done
done
echo "ALL DONE"
