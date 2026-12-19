"""Classical ML baselines: concatenate PET + clinical (+missing mask) + MRI
into one flat feature vector, fit a single scikit-learn estimator, evaluate
on val/test.

Same early-fusion pipeline as /app/model/XGBoost/train_xgboost.py (same
dataloader.py splits, same train.py label_mode definitions, same metrics/
confusion-matrix helpers) — only the estimator changes. Covers the four
"simple ML" baselines used across the multimodal-AD-diagnosis literature
(e.g. ProMUSE's baseline suite): SVM, Random Forest, Logistic Regression, KNN.

--model_type selects the estimator; each has its own hyperparameter flags
(plain defaults, no tuning, same spirit as XGBoost's un-tuned defaults).
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.append("/app/data_loader")
sys.path.append("/app/training_framework/main_model")

from dataloader import build_datasets, build_datasets_kfold
from train import (get_label_config, VALID_LABEL_MODES, compute_metrics,
                   save_confusion_matrix, parse_modalities)

MODEL_TYPES = ["svm", "random_forest", "logistic_regression", "knn"]

# Run-directory name prefix and default --output_dir per model type — keeps
# each baseline's runs in its own /app/training_log/<...> root, same layout
# as /app/training_log/xgboost, so baseline_summay.ipynb can register each
# one with its own BASELINES[...] entry.
MODEL_TAG = {
    "svm": "svm_baseline",
    "random_forest": "random_forest",
    "logistic_regression": "logistic_regression",
    "knn": "knn",
}
RUN_PREFIX = {
    "svm": "svm",
    "random_forest": "rf",
    "logistic_regression": "lr",
    "knn": "knn",
}


def set_seed(seed):
    np.random.seed(seed)


# Written out in this order so the full set keeps the directory name the earlier runs
# already use (clinical_mri_pet), which is what lets those runs be skipped rather than
# retrained. The concatenation order below is unchanged for the same reason.
MOD_ORDER = ("clinical", "mri", "pet")


def modality_tag(selected):
    """Directory-name fragment for a modality subset; the full set reproduces the old name."""
    return "_".join(m for m in MOD_ORDER if m in selected)


def concat_features(ds, indices, selected=MOD_ORDER):
    """Early fusion: [PET | clinical | clinical_missing_mask | MRI], flat vector per sample.

    A modality left out of `selected` contributes no columns at all, rather than a block of
    zeros. That is the honest way to train a classical baseline that will never see the
    modality: padding with zeros would instead measure how the model copes with a constant
    feature block, which is a different question.
    """
    blocks = []
    if "pet" in selected:
        blocks.append(ds.pet_matrix[indices])
    if "clinical" in selected:
        blocks.append(ds.clinical_matrix[indices])
        blocks.append(ds.clinical_missing_mask[indices])
    if "mri" in selected:
        blocks.append(ds.mri_matrix[indices])
    if not blocks:
        raise ValueError("At least one modality must be selected.")
    X = np.concatenate(blocks, axis=1)
    y = ds.labels[indices]
    return X, y


def build_model(args, num_classes):
    if args.model_type == "svm":
        return SVC(
            kernel=args.svm_kernel,
            C=args.svm_c,
            gamma=args.svm_gamma,
            probability=True,
            random_state=args.seed,
        )
    if args.model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=args.rf_n_estimators,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            random_state=args.seed,
            n_jobs=-1,
        )
    if args.model_type == "logistic_regression":
        return LogisticRegression(
            C=args.lr_c,
            max_iter=args.lr_max_iter,
            multi_class="auto",
            random_state=args.seed,
        )
    if args.model_type == "knn":
        return KNeighborsClassifier(
            n_neighbors=args.knn_n_neighbors,
            weights=args.knn_weights,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_type: {args.model_type}")


def hyperparam_tag(args):
    """Short string of this model's hyperparameters, for the run directory name."""
    if args.model_type == "svm":
        return f"kernel{args.svm_kernel}_C{args.svm_c}_gamma{args.svm_gamma}"
    if args.model_type == "random_forest":
        return f"nest{args.rf_n_estimators}_depth{args.rf_max_depth}_minleaf{args.rf_min_samples_leaf}"
    if args.model_type == "logistic_regression":
        return f"C{args.lr_c}_maxiter{args.lr_max_iter}"
    if args.model_type == "knn":
        return f"k{args.knn_n_neighbors}_weights{args.knn_weights}"
    raise ValueError(f"Unknown model_type: {args.model_type}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_type", type=str, required=True, choices=MODEL_TYPES)

    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl"])
    parser.add_argument("--label_mode", type=str, default="Multiclass", choices=VALID_LABEL_MODES)
    parser.add_argument("--modalities", type=str, default="clinical,mri,pet",
                        help="Comma-separated subset to train on. Omitted modalities "
                             "contribute no columns; the run directory name records which "
                             "were used.")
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

    parser.add_argument("--output_dir", type=Path, default=None,
        help="Defaults to /app/training_log/<model_type baseline root> if unset.")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=-1,
        help="Fold index (0 to n_splits-1). -1 = original single 70/20/10 split.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize", action="store_true",
        help="Z-score normalize features via dataloader using train-set statistics. "
             "Matters for SVM/LR/KNN (distance/gradient-based); a no-op for "
             "Random Forest's splits but kept for a uniform invocation across models.")

    # SVM hyperparameters
    parser.add_argument("--svm_kernel", type=str, default="rbf")
    parser.add_argument("--svm_c", type=float, default=1.0)
    parser.add_argument("--svm_gamma", type=str, default="scale")

    # Random Forest hyperparameters
    parser.add_argument("--rf_n_estimators", type=int, default=300)
    parser.add_argument("--rf_max_depth", type=int, default=None)
    parser.add_argument("--rf_min_samples_leaf", type=int, default=1)

    # Logistic Regression hyperparameters
    parser.add_argument("--lr_c", type=float, default=1.0)
    parser.add_argument("--lr_max_iter", type=int, default=2000)

    # KNN hyperparameters
    parser.add_argument("--knn_n_neighbors", type=int, default=5)
    parser.add_argument("--knn_weights", type=str, default="uniform", choices=["uniform", "distance"])

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.output_dir is None:
        args.output_dir = Path("/app/training_log") / MODEL_TAG[args.model_type]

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

    # SVM/LR/KNN are scale-sensitive; dataloader's --normalize z-scores using
    # train-set statistics already, but when --normalize is off (or for a
    # model_type that still wants a well-conditioned feature space) apply a
    # StandardScaler fit on train only. Random Forest ignores this in practice
    # (monotonic per-feature splits), so it's skipped there for speed.
    if args.model_type != "random_forest" and not args.normalize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

    print(f"Model: {args.model_type} | Dataset: {args.dataset} | label_mode: {args.label_mode} | "
          f"fold: {args.fold if args.fold >= 0 else 'single split'}")
    print(f"Feature dim ({modality_tag(selected_modalities)} concatenated): {X_train.shape[1]}")
    print(f"Train/Val/Test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    model = build_model(args, num_classes)
    model.fit(X_train, y_train)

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
    # xgboost's run_train_xgboost.sh (e.g.
    # xgb_adni_labelBinary_AD_clinical_mri_pet_nest300_..._fold0).
    fold_tag = f"_fold{args.fold}" if args.fold >= 0 else ""
    run_name = (
        f"{RUN_PREFIX[args.model_type]}_{args.dataset}_label{args.label_mode}"
        f"_{modality_tag(selected_modalities)}"
        f"_{hyperparam_tag(args)}_seed{args.seed}{fold_tag}"
    )
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "best_model.pkl"
    results_path = run_dir / "results.json"
    val_cm_path = run_dir / "val_confusion_matrix.csv"
    test_cm_path = run_dir / "test_confusion_matrix.csv"

    joblib.dump(model, model_path)
    with results_path.open("w") as f:
        json.dump({
            "model_type": args.model_type,
            "dataset": args.dataset, "label_mode": args.label_mode, "fold": args.fold,
            "modalities": modality_tag(selected_modalities),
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
