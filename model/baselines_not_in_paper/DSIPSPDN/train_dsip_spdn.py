"""Simplified reimplementation of the SPDN half of DSIP (Xu, Wang, Feng, Zhang & Ning,
"Domain-specific information preservation for Alzheimer's disease diagnosis with incomplete
multi-modality neuroimages", Medical Image Analysis, 2025,
https://doi.org/10.1016/j.media.2024.103448).

The published method is two stages: SIGAN (a GAN with error-aware pooling, context-aware
attention, and modality style transfer/ADAIN, all operating on raw 3D MRI/PET volumes) imputes a
missing modality's image, then SPDN (a cross-modality enhancement module, CME, plus a dual-head
classifier) does the actual diagnosis from complete-modality feature pairs. SIGAN's machinery
(deformable sampling fields, ADAIN style transfer, voxel-level reconstruction losses) is entirely
about generating missing 3D images and has no equivalent on this project's PUP/FreeSurfer
ROI-tabular data (there are no raw images to generate); it is not implemented here.

What is reused is SPDN's classification design, generalized from the paper's 2 modalities
(MRI, PET) to this project's 3 (clinical, MRI, PET):
  - each modality gets its own MLP encoder producing a feature vector Z_m (paper: CNN encoders
    with Dense Connection modules; ROI-tabular data needs no convolutions);
  - a CME module builds one shared "enhancement" vector from all three Z_m (paper: a 3x3x3
    convolution kernel from concatenated features; here a gating vector via an MLP, applied
    multiplicatively) and adds it back into each modality's own feature -- "encompass not only
    modality-specific information but also incorporate representations from the other modality";
  - a dual-head classifier per modality: a main head trained directly against the label, and an
    auxiliary head (shared across modalities, i.e. one small classifier applied to every
    modality's enhanced feature) whose output is pulled via KL divergence toward that modality's
    OWN main prediction. This mirrors the paper's point that tying main heads directly together
    risks a weak modality dragging a strong one down, so consistency is only enforced through the
    auxiliary side channel, never between the two main heads themselves.
  - the reported prediction is the average of the three modalities' main-head probabilities (the
    paper does not need this step since it only ever has two modalities and evaluates each
    branch's own main head against ground truth; averaging here gives this baseline the single
    per-fold prediction every other model in this project's comparison reports).

This assumes complete modalities at both train and test time -- no missing-modality imputation,
matching the plain, un-tuned-defaults spirit of every other DL baseline here.
"""

import argparse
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


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, dim, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, dim * 2), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(dim * 2, dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class DSIPSPDN(nn.Module):
    """Three-modality generalization of SPDN's CME + dual-head classifier."""

    def __init__(self, clinical_dim, mri_dim, pet_dim, num_classes, dim=128, dropout_rate=0.2):
        super().__init__()
        self.enc_clin = ModalityEncoder(clinical_dim, dim, dropout_rate)
        self.enc_mri = ModalityEncoder(mri_dim, dim, dropout_rate)
        self.enc_pet = ModalityEncoder(pet_dim, dim, dropout_rate)

        # CME: build one enhancement (gating) vector from all modalities, apply to each.
        self.cme = nn.Sequential(
            nn.Linear(dim * 3, dim), nn.ReLU(), nn.Linear(dim, dim), nn.Sigmoid())

        self.main_clin = nn.Linear(dim, num_classes)
        self.main_mri = nn.Linear(dim, num_classes)
        self.main_pet = nn.Linear(dim, num_classes)
        # Auxiliary head shared across modalities -- applied to every modality's enhanced
        # feature, pulled toward that same modality's own main prediction via KL divergence.
        self.aux_head = nn.Linear(dim, num_classes)

    def forward(self, clinical, mri, pet):
        z_clin, z_mri, z_pet = self.enc_clin(clinical), self.enc_mri(mri), self.enc_pet(pet)
        gate = self.cme(torch.cat([z_clin, z_mri, z_pet], dim=1))
        e_clin, e_mri, e_pet = z_clin * gate + z_clin, z_mri * gate + z_mri, z_pet * gate + z_pet

        main_clin, main_mri, main_pet = self.main_clin(e_clin), self.main_mri(e_mri), self.main_pet(e_pet)
        aux_clin, aux_mri, aux_pet = self.aux_head(e_clin), self.aux_head(e_mri), self.aux_head(e_pet)
        return (main_clin, main_mri, main_pet), (aux_clin, aux_mri, aux_pet)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dual_head_loss(mains, auxs, y, gamma_a):
    """L^c (main heads vs. ground truth) + gamma_a * L^a (auxiliary heads pulled toward their
    own modality's main prediction via KL, main heads never directly tied to each other)."""
    l_c = sum(F.cross_entropy(m, y) for m in mains)
    l_a = sum(F.kl_div(F.log_softmax(a, dim=1), F.softmax(m.detach(), dim=1), reduction="batchmean")
              for a, m in zip(auxs, mains))
    return l_c + gamma_a * l_a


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
    parser.add_argument("--output_dir", type=Path, default=Path("/app/training_log/dsip_spdn"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--gamma_a", type=float, default=0.25,
                        help="Weight of the auxiliary KL loss, matching the paper's gamma_a=0.25.")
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

    model = DSIPSPDN(clinical_dim, mri_dim, pet_dim, num_classes, dim=args.dim,
                      dropout_rate=args.dropout_rate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def blended_prob(mains):
        return torch.stack([F.softmax(m, dim=1) for m in mains], dim=0).mean(dim=0)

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
            mains, auxs = model(clin_tr[idx], mri_tr[idx], pet_tr[idx])
            loss = dual_head_loss(mains, auxs, y_tr[idx], args.gamma_a)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_mains, _ = model(clin_va, mri_va, pet_va)
            val_acc = (blended_prob(val_mains).argmax(1) == y_va).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_mains, _ = model(clin_va, mri_va, pet_va)
        test_mains, _ = model(clin_te, mri_te, pet_te)
        val_prob = blended_prob(val_mains).cpu().numpy()
        test_prob = blended_prob(test_mains).cpu().numpy()
    val_pred = val_prob.argmax(1)
    test_pred = test_prob.argmax(1)
    y_va_np, y_te_np = y_va.cpu().numpy(), y_te.cpu().numpy()

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"dsipspdn_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
                f"_dim{args.dim}_gamma{args.gamma_a}_lr{args.lr}_seed{args.seed}_fold{args.fold}")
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
