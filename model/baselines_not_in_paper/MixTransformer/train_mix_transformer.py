"""Simplified reimplementation of the middle-fusion mix-transformer from Duong, Tran & Gahm,
"Multimodal surface-based transformer model for early diagnosis of Alzheimer's disease",
Scientific Reports, 2025, https://doi.org/10.1038/s41598-025-90115-y.

The published method: cortical-surface features (FreeSurfer thickness/sulcal depth/curvature
from MRI, PETSurfer SUVR from each PET tracer) resampled onto a 6th-order icosphere and cut into
640 triangular patches per modality stream; each stream runs through L transformer blocks
(self-attention), then through mix-transformer blocks where each stream cross-attends to the
other (query from its own stream, key/value from the other: Z = MHCA(X1, X2) + X1), and the
streams' outputs are flattened, concatenated and classified through an FC layer. The paper shows
this middle fusion beating both early and late fusion (its Table 2). Defaults: 3 transformer + 3
mix-transformer blocks, 3 heads, hidden dim 192, dropout 0.1, Adam with a one-cycle cosine
schedule from 1e-3 to 1e-5, Gaussian noise injected into the inputs during training.

Adapted for this project's ROI-tabular data: there are no cortical-surface meshes here, so the
icosphere patches become a dense tokenizer per modality (LayerNorm -> Linear -> reshape into
`num_tokens` tokens). The paper has two streams (MRI, PET); here there are three (clinical,
MRI, PET), and each stream's cross-attention takes its key/value from the concatenation of the
other two streams' tokens. The paper's architecture defaults, learning-rate schedule and noise
injection are kept.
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


class MLP(nn.Module):
    def __init__(self, dim, dropout_rate):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout_rate),
                                 nn.Linear(dim * 4, dim), nn.Dropout(dropout_rate))

    def forward(self, x):
        return self.net(x)


class SelfBlock(nn.Module):
    """Eqs. (1)-(2): Z = MHSA(X) + X; X' = MLP(Z) + Z, pre-norm."""

    def __init__(self, dim, heads, dropout_rate):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout_rate, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, dropout_rate)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class MixBlock(nn.Module):
    """Eqs. (3)-(6): Z = MHCA(X1, X2) + X1 (query from X1, key/value from X2); X' = MLP(Z) + Z."""

    def __init__(self, dim, heads, dropout_rate):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout_rate, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, dropout_rate)

    def forward(self, x, other):
        kv = self.norm_kv(other)
        x = x + self.attn(self.norm_q(x), kv, kv, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class MixTransformer(nn.Module):
    def __init__(self, in_dims, num_classes, dim=192, heads=3, num_tokens=8, depth=3,
                 mix_depth=3, dropout_rate=0.1):
        super().__init__()
        self.num_tokens, self.dim = num_tokens, dim
        n_mod = len(in_dims)
        self.tokenizers = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, num_tokens * dim)) for d in in_dims)
        self.pos = nn.Parameter(torch.randn(n_mod, num_tokens, dim) * 0.02)
        self.self_blocks = nn.ModuleList(
            nn.ModuleList(SelfBlock(dim, heads, dropout_rate) for _ in range(depth))
            for _ in range(n_mod))
        self.mix_blocks = nn.ModuleList(
            nn.ModuleList(MixBlock(dim, heads, dropout_rate) for _ in range(mix_depth))
            for _ in range(n_mod))
        self.fc = nn.Sequential(nn.LayerNorm(n_mod * num_tokens * dim),
                                nn.Linear(n_mod * num_tokens * dim, dim), nn.GELU(),
                                nn.Dropout(dropout_rate))
        self.head = nn.Linear(dim, num_classes)

    def forward(self, inputs):
        streams = []
        for i, (tok, x) in enumerate(zip(self.tokenizers, inputs)):
            t = tok(x).view(x.shape[0], self.num_tokens, self.dim) + self.pos[i]
            for block in self.self_blocks[i]:
                t = block(t)
            streams.append(t)
        for layer in range(len(self.mix_blocks[0])):
            streams = [
                self.mix_blocks[i][layer](
                    s, torch.cat([o for j, o in enumerate(streams) if j != i], dim=1))
                for i, s in enumerate(streams)
            ]
        fused = torch.cat([s.flatten(1) for s in streams], dim=1)
        return self.head(self.fc(fused))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    parser.add_argument("--output_dir", type=Path, default=Path("/app/training_log/mix_transformer"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--num_tokens", type=int, default=8)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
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

    def modality_tensors(indices):
        clinical = np.concatenate(
            [ds.clinical_matrix[indices], ds.clinical_missing_mask[indices]], axis=1)
        mods = [clinical, ds.mri_matrix[indices], ds.pet_matrix[indices]]
        return ([torch.tensor(m, dtype=torch.float32, device=device) for m in mods],
                torch.tensor(ds.labels[indices], dtype=torch.long, device=device))

    x_tr, y_tr = modality_tensors(train_idx)
    x_va, y_va = modality_tensors(val_idx)
    x_te, y_te = modality_tensors(test_idx)
    in_dims = [m.shape[1] for m in x_tr]
    print(f"Dataset: {args.dataset} | label_mode: {args.label_mode} | fold: {args.fold}")
    print(f"clinical/mri/pet dims={in_dims} | train/val/test = "
          f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    model = MixTransformer(in_dims, num_classes, dim=args.dim, heads=args.heads,
                           num_tokens=args.num_tokens, dropout_rate=args.dropout_rate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_train = y_tr.shape[0]
    steps_per_epoch = max(1, (n_train + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
        anneal_strategy="cos", final_div_factor=args.lr / args.min_lr / 25.0)

    best_val_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, args.batch_size):
            idx = perm[start:start + args.batch_size]
            if idx.shape[0] >= 2:
                optimizer.zero_grad(set_to_none=True)
                batch = [m[idx] + args.noise_std * torch.randn_like(m[idx]) for m in x_tr]
                loss = F.cross_entropy(model(batch), y_tr[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(x_va).argmax(1) == y_va).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.softmax(model(x_va), dim=1).cpu().numpy()
        test_prob = torch.softmax(model(x_te), dim=1).cpu().numpy()
    val_pred, test_pred = val_prob.argmax(1), test_prob.argmax(1)
    y_va_np, y_te_np = y_va.cpu().numpy(), y_te.cpu().numpy()

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"mixtransformer_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
                f"_dim{args.dim}_tok{args.num_tokens}_lr{args.lr}_seed{args.seed}_fold{args.fold}")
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
