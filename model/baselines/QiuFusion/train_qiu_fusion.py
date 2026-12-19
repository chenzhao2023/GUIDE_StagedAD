"""Simplified reimplementation of the multimodal fusion model from Qiu et al., "Development and
validation of an interpretable deep learning framework for Alzheimer's disease classification",
Brain 143(6), 1920-1933, 2020 (a comparison baseline in 3MT, Liu et al., NeuroImage 2023).

The published method is two-stage. Stage 1: a fully convolutional network (FCN), trained on MRI
patches, turns each subject's MRI into a disease probability map, and the map's values at
high-risk locations become the subject's imaging features. Stage 2: an MLP takes those
MRI-derived features together with non-imaging variables (age, gender, MMSE) and outputs the
final diagnosis.

Adapted for this project's ROI-tabular data: there is no raw MRI to run an FCN over, so stage 1
is one small MLP classifier per imaging modality (MRI and PET; the paper had only MRI), and its
class-probability output plays the role of the disease-probability features. Stage 2 is an MLP on
[MRI-stage probabilities, PET-stage probabilities, the full clinical block]. The stage-1 outputs
fed to stage 2 for the training rows come from 5-fold cross-fitting inside the training split,
so stage 2 never learns from stage-1 predictions on rows stage 1 was fitted to; validation and
test rows get predictions from a stage-1 model fitted on the whole training split.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

sys.path.append(str(P.DATA_LOADER))
sys.path.append(str(P.TRAINING))
sys.path.append(str(P.CLASSICAL_ML))

from dataloader import build_datasets_kfold
from train import get_label_config, VALID_LABEL_MODES, compute_metrics, save_confusion_matrix


def mlp(in_dim, hidden, out_dim, dropout_rate):
    layers, prev = [nn.LayerNorm(in_dim)], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout_rate)]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def fit(model, x_tr, y_tr, x_va, y_va, args):
    """Train with Adam + cross-entropy, keep the checkpoint with the best validation accuracy."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = y_tr.shape[0]
    best_acc, best_state = -1.0, None
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=x_tr.device)
        for start in range(0, n, args.batch_size):
            idx = perm[start:start + args.batch_size]
            if idx.shape[0] < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x_tr[idx]), y_tr[idx]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            acc = (model(x_va).argmax(1) == y_va).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best_acc


def predict_proba(model, x):
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)


def stage1_features(x_tr, y_tr, x_va, y_va, x_te, num_classes, args, device):
    """Cross-fitted class probabilities on the training rows; full-train-fit ones on val/test."""
    train_probs = torch.zeros(x_tr.shape[0], num_classes, device=device)
    skf = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
    for inner_tr, inner_ho in skf.split(np.zeros(len(y_tr)), y_tr.cpu().numpy()):
        inner_tr = torch.tensor(inner_tr, device=device)
        inner_ho = torch.tensor(inner_ho, device=device)
        model = mlp(x_tr.shape[1], [128, 64], num_classes, args.dropout_rate).to(device)
        model, _ = fit(model, x_tr[inner_tr], y_tr[inner_tr], x_va, y_va, args)
        train_probs[inner_ho] = predict_proba(model, x_tr[inner_ho])
    model = mlp(x_tr.shape[1], [128, 64], num_classes, args.dropout_rate).to(device)
    model, best_acc = fit(model, x_tr, y_tr, x_va, y_va, args)
    return train_probs, predict_proba(model, x_va), predict_proba(model, x_te), best_acc


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl", "table"])
    parser.add_argument("--label_mode", type=str, default="Multiclass", choices=VALID_LABEL_MODES)
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--pet_csv", type=Path,
        default=(P.THESIS_ADNI_TABLES / "pet_features_clean.csv"))
    parser.add_argument("--clinical_csv", type=Path,
        default=(P.THESIS_ADNI_TABLES / "clinical_features_clean.csv"))
    parser.add_argument("--mapping_csv", type=Path,
        default=(P.THESIS_ADNI_TABLES / "image_data_id_subject_visit_mapping_clean.csv"))
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "qiu_fusion"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--inner_folds", type=int, default=5)
    parser.add_argument("--dropout_rate", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    label_config = get_label_config(args.label_mode)
    class_names, class_ids = label_config["class_names"], label_config["class_ids"]
    num_classes = len(class_ids)

    ds, subsets, _ = build_datasets_kfold(
        label_map=label_config["label_map"], n_splits=args.n_splits, fold=args.fold, seed=args.seed,
        dataset=args.dataset, data_dir=args.data_dir,
        pet_csv=args.pet_csv, clinical_csv=args.clinical_csv, mapping_csv=args.mapping_csv,
        normalize=True,
    )
    train_idx, val_idx, test_idx = (subsets[s].indices for s in ("train", "val", "test"))

    def tensors(indices):
        clinical = np.concatenate(
            [ds.clinical_matrix[indices], ds.clinical_missing_mask[indices]], axis=1)
        as_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        return (as_t(clinical), as_t(ds.mri_matrix[indices]), as_t(ds.pet_matrix[indices]),
                torch.tensor(ds.labels[indices], dtype=torch.long, device=device))

    c_tr, m_tr, p_tr, y_tr = tensors(train_idx)
    c_va, m_va, p_va, y_va = tensors(val_idx)
    c_te, m_te, p_te, y_te = tensors(test_idx)
    print(f"Dataset: {args.dataset} | label_mode: {args.label_mode} | fold: {args.fold}")
    print(f"clinical/mri/pet dims={[c_tr.shape[1], m_tr.shape[1], p_tr.shape[1]]} | "
          f"train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    mri_tr, mri_va, mri_te, mri_acc = stage1_features(m_tr, y_tr, m_va, y_va, m_te, num_classes, args, device)
    pet_tr, pet_va, pet_te, pet_acc = stage1_features(p_tr, y_tr, p_va, y_va, p_te, num_classes, args, device)
    print(f"  stage 1 best val acc: MRI={mri_acc:.4f} PET={pet_acc:.4f}")

    s2_tr = torch.cat([mri_tr, pet_tr, c_tr], dim=1)
    s2_va = torch.cat([mri_va, pet_va, c_va], dim=1)
    s2_te = torch.cat([mri_te, pet_te, c_te], dim=1)
    stage2 = mlp(s2_tr.shape[1], [64, 32], num_classes, args.dropout_rate).to(device)
    stage2, s2_acc = fit(stage2, s2_tr, y_tr, s2_va, y_va, args)
    print(f"  stage 2 best val acc: {s2_acc:.4f}")

    val_prob = predict_proba(stage2, s2_va).cpu().numpy()
    test_prob = predict_proba(stage2, s2_te).cpu().numpy()
    val_pred, test_pred = val_prob.argmax(1), test_prob.argmax(1)
    y_va_np, y_te_np = y_va.cpu().numpy(), y_te.cpu().numpy()

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"qiufusion_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
                f"_lr{args.lr}_seed{args.seed}_fold{args.fold}")
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "results.json").open("w") as f:
        json.dump({
            "dataset": args.dataset, "label_mode": args.label_mode, "fold": args.fold,
            "class_names": class_names,
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            "val": val_metrics, "test": test_metrics,
        }, f, indent=2)
    save_confusion_matrix(y_va_np, val_pred, class_names, class_ids, run_dir / "val_confusion_matrix.csv")
    save_confusion_matrix(y_te_np, test_pred, class_names, class_ids, run_dir / "test_confusion_matrix.csv")
    print(f"Saved results: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
