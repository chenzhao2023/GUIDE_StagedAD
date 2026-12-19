"""Simplified reimplementation of 3MT (Liu, Liu, Zhang, To, Nasrallah & Chandra, "Cascaded
Multi-Modal Mixing Transformers for Alzheimer's Disease Classification with Incomplete Data",
NeuroImage, 2023, https://doi.org/10.1016/j.neuroimage.2023.120267).

The published method: a learned latent query is refined by a sequence of Cascaded Modality
Transformers (CMTs), one per modality, each injecting that modality's embedding into the query
via cross-attention. A final classifier reads the fully-injected query. The paper's clinical
scalars (age, MMSE, etc.) already use exactly this project's kind of tabular "ordinal embedding"
(a linear layer per scalar); the only modality that needs image-specific machinery is 3D MRI,
which this project does not have in raw image form (PUP/FreeSurfer ROI tabular features instead).

Adapted here: clinical, MRI, and PET are each this project's own ROI-tabular vector, so each gets
one modality-level embedding (LayerNorm + Linear to the shared token dimension) instead of the
paper's one-embedding-per-scalar-feature scheme, and instead of a CNN-transformer image encoder
for MRI. Order of CMT injection is clinical -> MRI -> PET, matching this project's own
cheap-anchor-then-neighbor convention.

The paper's Modality Dropout (MDrop, randomly zeroing modality embeddings during training to
handle missing-data scenarios) and its per-CMT auxiliary classification outputs both exist
specifically to make the model robust to missing modalities at inference time. Neither is
implemented here: this baseline assumes all three modalities are present, exactly like every
other from-scratch DL baseline in this project's comparison (MLP / ResNet-MLP / FT-Transformer /
SNN / TabNet). What is reused from the paper is the CMT cascade itself: self-attention on the
running query, then cross-attention against the current modality's embedding, then an MLP block
-- the mechanism the paper's ablation (Table 6) shows is what actually drives its accuracy gains
over a plain concatenation baseline.

Same 5-fold protocol, results.json schema, and plain-un-tuned-defaults spirit as every other
baseline here.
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

sys.path.append(str(P.DATA_LOADER))
sys.path.append(str(P.TRAINING))
sys.path.append(str(P.CLASSICAL_ML))

from dataloader import build_datasets_kfold
from train import get_label_config, VALID_LABEL_MODES, compute_metrics, save_confusion_matrix


class CMT(nn.Module):
    """One Cascaded Modality Transformer block: self-attention on the running query, then
    cross-attention injecting the current modality's embedding, then an MLP -- Eqs. (1)-(3) and
    Fig. 3 of the paper, both residual with pre-norm."""

    def __init__(self, dim, heads, dropout_rate):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout_rate, batch_first=True)
        self.norm_ca = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout_rate, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout_rate), nn.Linear(dim * 4, dim))

    def forward(self, q, modality_token):
        q_n = self.norm_sa(q)
        q = q + self.self_attn(q_n, q_n, q_n, need_weights=False)[0]
        q_n = self.norm_ca(q)
        q = q + self.cross_attn(q_n, modality_token, modality_token, need_weights=False)[0]
        q = q + self.mlp(self.norm_mlp(q))
        return q


class ThreeMT(nn.Module):
    def __init__(self, clinical_dim, mri_dim, pet_dim, num_classes, dim=128, heads=4,
                 dropout_rate=0.1):
        super().__init__()
        self.clin_embed = nn.Sequential(nn.LayerNorm(clinical_dim), nn.Linear(clinical_dim, dim))
        self.mri_embed = nn.Sequential(nn.LayerNorm(mri_dim), nn.Linear(mri_dim, dim))
        self.pet_embed = nn.Sequential(nn.LayerNorm(pet_dim), nn.Linear(pet_dim, dim))
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.cmt_clin = CMT(dim, heads, dropout_rate)
        self.cmt_mri = CMT(dim, heads, dropout_rate)
        self.cmt_pet = CMT(dim, heads, dropout_rate)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, clinical, mri, pet):
        batch = clinical.shape[0]
        q = self.query.expand(batch, -1, -1)
        q = self.cmt_clin(q, self.clin_embed(clinical).unsqueeze(1))
        q = self.cmt_mri(q, self.mri_embed(mri).unsqueeze(1))
        q = self.cmt_pet(q, self.pet_embed(pet).unsqueeze(1))
        return self.head(q.squeeze(1))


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
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "three_mt"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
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

    model = ThreeMT(clinical_dim, mri_dim, pet_dim, num_classes, dim=args.dim, heads=args.heads,
                     dropout_rate=args.dropout_rate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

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
            logits = model(clin_tr[idx], mri_tr[idx], pet_tr[idx])
            loss = criterion(logits, y_tr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(clin_va, mri_va, pet_va)
            val_acc = (val_logits.argmax(1) == y_va).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.softmax(model(clin_va, mri_va, pet_va), dim=1).cpu().numpy()
        test_prob = torch.softmax(model(clin_te, mri_te, pet_te), dim=1).cpu().numpy()
    val_pred = val_prob.argmax(1)
    test_pred = test_prob.argmax(1)
    y_va_np, y_te_np = y_va.cpu().numpy(), y_te.cpu().numpy()

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"threemt_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
                f"_dim{args.dim}_heads{args.heads}_lr{args.lr}_seed{args.seed}_fold{args.fold}")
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
