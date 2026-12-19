"""Simplified reimplementation of the disentanglement-based imputation (DI) module of MDSFD-Net
(Jia, Zhang & Jia, "MDSFD-Net: Alzheimer's disease diagnosis with missing modality via
disentanglement learning and feature distillation", Neural Networks, 2026,
https://doi.org/10.1016/j.neunet.2025.108128).

The published method has two modules: DI splits each modality's features into modality-shared
and modality-specific parts (via a shared constraint objective plus a spatial-channel modality
disentanglement, SCMD, contrastive loss operating on 3D voxel feature maps), and SFD (a
teacher-student regularized knowledge distillation module, R-KD) transfers modality-specific
information from complete to missing modalities at test time. SFD exists purely to handle missing
modalities and is not implemented here, matching this project's other from-scratch DL baselines,
which all assume complete modalities.

SCMD's own contrastive learning is defined over spatial (voxel position) and channel dimensions
of a 3D feature map -- "same modality, different position" as positive pairs, "different
modality, same position" as negative pairs. This project's PUP/FreeSurfer ROI-tabular features
have no spatial or channel structure to exploit (each modality is one flat vector), so this is
simplified to the modality-level equivalent of the same idea: modality-specific vectors of
DIFFERENT modalities (same subject) are pushed apart via cosine similarity, in place of the
paper's per-voxel contrastive loss. This keeps the disentanglement objective the SCMD loss is
actually for (specific features should differ across modalities) without inventing spatial
structure that is not present in the data.

Generalized from the paper's 2 modalities (MRI, PET) to this project's 3 (clinical, MRI, PET).
Kept: the shared encoder (one set of weights applied to all three modalities, after a per-modality
linear projection to a common input width, so it can actually be shared) producing F_sh_m, a
modality-specific encoder per modality producing F_sp_m, the shared constraint objective L_sco
(MSE pulling F_sh_m of different modalities together), and the simplified specific-separation
loss L_sd described above. All six feature vectors are concatenated and classified directly
(the paper's missing-modality path additionally does a self-attention fusion over shared,
specific, and imputed-missing features; with all three modalities present here that reduces to
concatenation, so no self-attention fusion is implemented).
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append("/app/data_loader")
sys.path.append("/app/training_framework/main_model")
sys.path.append("/app/model/ClassicalML")

from dataloader import build_datasets_kfold
from train import get_label_config, VALID_LABEL_MODES, compute_metrics, save_confusion_matrix

MODALITIES = ("clinical", "mri", "pet")


class SharedEncoder(nn.Module):
    """One set of weights, applied to every modality after its own input projection --
    this is what makes it actually "shared" across modalities of different raw dimensionality."""

    def __init__(self, dim, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(dim, dim))

    def forward(self, x):
        return self.net(x)


class SpecificEncoder(nn.Module):
    def __init__(self, in_dim, dim, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(dim, dim))

    def forward(self, x):
        return self.net(x)


class MDSFD(nn.Module):
    def __init__(self, clinical_dim, mri_dim, pet_dim, num_classes, dim=128, dropout_rate=0.2):
        super().__init__()
        in_dims = {"clinical": clinical_dim, "mri": mri_dim, "pet": pet_dim}
        self.proj = nn.ModuleDict({
            m: nn.Sequential(nn.LayerNorm(in_dims[m]), nn.Linear(in_dims[m], dim))
            for m in MODALITIES
        })
        self.shared_encoder = SharedEncoder(dim, dropout_rate)  # one set of weights, all modalities
        self.specific_encoders = nn.ModuleDict({
            m: SpecificEncoder(in_dims[m], dim, dropout_rate) for m in MODALITIES
        })
        self.classifier = nn.Sequential(
            nn.Linear(dim * 6, dim), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(dim, num_classes))

    def forward(self, inputs):
        """inputs: dict[modality] -> raw tensor. Returns (logits, f_sh dict, f_sp dict)."""
        f_sh = {m: self.shared_encoder(self.proj[m](inputs[m])) for m in MODALITIES}
        f_sp = {m: self.specific_encoders[m](inputs[m]) for m in MODALITIES}
        fused = torch.cat([f_sh[m] for m in MODALITIES] + [f_sp[m] for m in MODALITIES], dim=1)
        return self.classifier(fused), f_sh, f_sp


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def shared_constraint_loss(f_sh):
    """L_sco: MSE between every pair of modalities' shared features, pulling them together."""
    pairs = list(itertools.combinations(MODALITIES, 2))
    return sum(F.mse_loss(f_sh[a], f_sh[b]) for a, b in pairs) / len(pairs)


def specific_separation_loss(f_sp):
    """Simplified SCMD stand-in: cosine similarity between every pair of modalities' specific
    features, pushed toward zero (different modalities' specific information should differ)."""
    pairs = list(itertools.combinations(MODALITIES, 2))
    sims = [F.cosine_similarity(f_sp[a], f_sp[b], dim=1).mean() for a, b in pairs]
    return sum(sims) / len(pairs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl"])
    parser.add_argument("--label_mode", type=str, default="Multiclass", choices=VALID_LABEL_MODES)
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--pet_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/pet_features_clean.csv"))
    parser.add_argument("--clinical_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/clinical_features_clean.csv"))
    parser.add_argument("--mapping_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/image_data_id_subject_visit_mapping_clean.csv"))
    parser.add_argument("--output_dir", type=Path, default=Path("/app/training_log/mdsfd"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--lambda_sco", type=float, default=1.0)
    parser.add_argument("--lambda_sd", type=float, default=1.0)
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
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    ds, subsets, split_info = build_datasets_kfold(
        label_map=label_config["label_map"], n_splits=args.n_splits, fold=args.fold, seed=args.seed,
        dataset=args.dataset, data_dir=args.data_dir,
        pet_csv=args.pet_csv, clinical_csv=args.clinical_csv, mapping_csv=args.mapping_csv,
        normalize=True,
    )
    train_idx = subsets["train"].indices
    val_idx = subsets["val"].indices
    test_idx = subsets["test"].indices

    def modality_tensors(indices):
        clinical = np.concatenate(
            [ds.clinical_matrix[indices], ds.clinical_missing_mask[indices]], axis=1)
        return (torch.tensor(clinical, dtype=torch.float32),
                torch.tensor(ds.mri_matrix[indices], dtype=torch.float32),
                torch.tensor(ds.pet_matrix[indices], dtype=torch.float32),
                torch.tensor(ds.labels[indices], dtype=torch.long))

    clin_tr, mri_tr, pet_tr, y_tr = modality_tensors(train_idx)
    clin_va, mri_va, pet_va, y_va = modality_tensors(val_idx)
    clin_te, mri_te, pet_te, y_te = modality_tensors(test_idx)
    clinical_dim, mri_dim, pet_dim = clin_tr.shape[1], mri_tr.shape[1], pet_tr.shape[1]

    print(f"Dataset: {args.dataset} | label_mode: {args.label_mode} | fold: {args.fold}")
    print(f"clinical_dim={clinical_dim} mri_dim={mri_dim} pet_dim={pet_dim} | "
          f"train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    clin_tr, mri_tr, pet_tr, y_tr = (t.to(device) for t in (clin_tr, mri_tr, pet_tr, y_tr))
    clin_va, mri_va, pet_va, y_va = (t.to(device) for t in (clin_va, mri_va, pet_va, y_va))
    clin_te, mri_te, pet_te, y_te = (t.to(device) for t in (clin_te, mri_te, pet_te, y_te))

    def as_dict(clinical, mri, pet):
        return {"clinical": clinical, "mri": mri, "pet": pet}

    model = MDSFD(clinical_dim, mri_dim, pet_dim, num_classes, dim=args.dim,
                   dropout_rate=args.dropout_rate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_train = clin_tr.shape[0]
    best_val_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, args.batch_size):
            idx = perm[start:start + args.batch_size]
            if idx.shape[0] < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits, f_sh, f_sp = model(as_dict(clin_tr[idx], mri_tr[idx], pet_tr[idx]))
            loss = (F.cross_entropy(logits, y_tr[idx])
                    + args.lambda_sco * shared_constraint_loss(f_sh)
                    + args.lambda_sd * specific_separation_loss(f_sp))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _, _ = model(as_dict(clin_va, mri_va, pet_va))
            val_acc = (val_logits.argmax(1) == y_va).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits, _, _ = model(as_dict(clin_va, mri_va, pet_va))
        test_logits, _, _ = model(as_dict(clin_te, mri_te, pet_te))
        val_prob = torch.softmax(val_logits, dim=1).cpu().numpy()
        test_prob = torch.softmax(test_logits, dim=1).cpu().numpy()
    val_pred = val_prob.argmax(1)
    test_pred = test_prob.argmax(1)
    y_va_np, y_te_np = y_va.cpu().numpy(), y_te.cpu().numpy()

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"mdsfd_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
                f"_dim{args.dim}_lr{args.lr}_seed{args.seed}_fold{args.fold}")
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
