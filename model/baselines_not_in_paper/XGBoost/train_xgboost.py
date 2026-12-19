"""XGBoost baseline: concatenate PET + clinical (+missing mask) + MRI into
one flat feature vector, train a single XGBClassifier, evaluate on val/test.

No cross-attention, no fusion logic, no uncertainty — just early-fusion
concatenation into the simplest strong tabular baseline, for comparison
against UDD's evidential multi-stream transformer. Uses the same
dataloader.py splits (and the same train.py label_mode definitions) as UDD
so the comparison is apples-to-apples.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

sys.path.append("/app/data_loader")
sys.path.append("/app/training_framework/main_model")

from dataloader import build_datasets, build_datasets_kfold
from train import (get_label_config, VALID_LABEL_MODES, compute_metrics,
                   save_confusion_matrix, parse_modalities)

# concat_features / modality_tag live in the ClassicalML baseline; importing them rather than
# copying keeps the two baseline families on one feature definition.
sys.path.insert(0, str(Path("/app/model/ClassicalML")))
from train_classical import concat_features, modality_tag, MOD_ORDER  # noqa: E402


def set_seed(seed):
    np.random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl"])
    parser.add_argument("--label_mode", type=str, default="Multiclass", choices=VALID_LABEL_MODES)
    parser.add_argument("--modalities", type=str, default="clinical,mri,pet",
                        help="Comma-separated subset to train on. Omitted modalities "
                             "contribute no columns.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Package directory (same convention as train.py --data_dir).",
    )
    parser.add_argument("--pet_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/pet_features_clean.csv"))
    parser.add_argument("--clinical_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/clinical_features_clean.csv"))
    parser.add_argument("--mapping_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/image_data_id_subject_visit_mapping_clean.csv"))

    parser.add_argument("--output_dir", type=Path, default=Path("/app/training_log/xgboost_checkpoints"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=-1,
        help="Fold index (0 to n_splits-1). -1 = original single 70/20/10 split.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize", action="store_true",
        help="Z-score normalize features via dataloader (doesn't affect tree splits, "
             "kept only so the same --normalize flag works across scripts).")

    # XGBoost hyperparameters — plain defaults, no tuning.
    parser.add_argument("--n_estimators", type=int, default=300)
    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample_bytree", type=float, default=0.8)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    selected_modalities, _, _, _ = parse_modalities(args.modalities)
    label_config = get_label_config(args.label_mode)
    label_map = label_config["label_map"]
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    loader_kwargs = dict(
        label_map=label_map,
        dataset=args.dataset,
        normalize=args.normalize,
        seed=args.seed,
        data_dir=args.data_dir,
        pet_csv=args.pet_csv,
        clinical_csv=args.clinical_csv,
        mapping_csv=args.mapping_csv,
    )
    if args.fold >= 0:
        ds, subsets, split_info = build_datasets_kfold(
            n_splits=args.n_splits, fold=args.fold, **loader_kwargs,
        )
    else:
        ds, subsets, split_info = build_datasets(**loader_kwargs)

    train_idx = subsets["train"].indices
    val_idx = subsets["val"].indices
    test_idx = subsets["test"].indices

    X_train, y_train = concat_features(ds, train_idx, selected_modalities)
    X_val, y_val = concat_features(ds, val_idx, selected_modalities)
    X_test, y_test = concat_features(ds, test_idx, selected_modalities)

    print(f"Dataset: {args.dataset} | label_mode: {args.label_mode} | "
          f"fold: {args.fold if args.fold >= 0 else 'single split'}")
    print(f"Feature dim (PET+clinical+mask+MRI concatenated): {X_train.shape[1]}")
    print(f"Train/Val/Test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    model = XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        objective="multi:softprob" if num_classes > 2 else "binary:logistic",
        eval_metric="mlogloss" if num_classes > 2 else "logloss",
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    results = {}
    predictions = {}
    for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)
        metrics = compute_metrics(y, y_pred, y_prob, num_classes)
        results[split_name] = metrics
        predictions[split_name] = (y, y_pred)
        print(f"\n{split_name} metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    # Same run-directory-per-hyperparameter-set naming convention as
    # run_train.sh's UDD checkpoints (e.g.
    # v3_adni_labelBinary_AD_clinical_mri_pet_dim64_..._fold0), so a listing
    # of --output_dir reads the same way for both model families.
    fold_tag = f"_fold{args.fold}" if args.fold >= 0 else ""
    run_name = (
        f"xgb_{args.dataset}_label{args.label_mode}_{modality_tag(selected_modalities)}"
        f"_nest{args.n_estimators}_depth{args.max_depth}_lr{args.learning_rate}"
        f"_sub{args.subsample}_col{args.colsample_bytree}_seed{args.seed}{fold_tag}"
    )
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "best_model.json"
    results_path = run_dir / "results.json"
    val_cm_path = run_dir / "val_confusion_matrix.csv"
    test_cm_path = run_dir / "test_confusion_matrix.csv"

    model.save_model(model_path)
    with results_path.open("w") as f:
        json.dump({
            "dataset": args.dataset, "label_mode": args.label_mode, "fold": args.fold,
            "class_names": class_names, "feature_dim": int(X_train.shape[1]),
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            **results,
        }, f, indent=2)
    save_confusion_matrix(*predictions["val"], class_names, class_ids, val_cm_path)
    save_confusion_matrix(*predictions["test"], class_names, class_ids, test_cm_path)

    print(f"\nSaved model:   {model_path}")
    print(f"Saved results: {results_path}")
    print(f"Saved val confusion matrix:  {val_cm_path}")
    print(f"Saved test confusion matrix: {test_cm_path}")


if __name__ == "__main__":
    main()
