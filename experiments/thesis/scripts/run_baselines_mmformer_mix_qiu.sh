#!/bin/bash
PY=/app/.venv/bin/python
declare -A S=([mmformer]=/app/model/MMFormer/train_mmformer.py [mix_transformer]=/app/model/MixTransformer/train_mix_transformer.py [qiu_fusion]=/app/model/QiuFusion/train_qiu_fusion.py)
declare -A D=([adni]="" [oasis]="--data_dir /app/oasis_pet_clinical_aseg_package" [aibl]="--data_dir /app/aibl_pet_clinical_aseg_package")
for m in mmformer mix_transformer qiu_fusion; do
  for ds in adni oasis aibl; do for lm in Binary_AD Binary_MCI Multiclass; do for f in 0 1 2 3 4; do
    existing=$(find /app/training_log/$m -maxdepth 1 -type d -name "*_${ds}_label${lm}_*_fold${f}" 2>/dev/null)
    if [ -n "$existing" ] && [ -f "$existing/results.json" ]; then echo "skip $m $ds $lm $f"; continue; fi
    echo "=== $m | $ds | $lm | fold $f ==="
    $PY ${S[$m]} --dataset $ds --label_mode $lm --fold $f ${D[$ds]} >> /app/training_log/_grid_logs/${m}.log 2>&1 \
      || echo "!!! FAILED: $m $ds $lm $f"
  done; done; done
done
echo "ALL DONE"
