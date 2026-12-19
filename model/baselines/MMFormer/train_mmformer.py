"""Simplified reimplementation of mmFormer (Zhang et al., "mmFormer: Multimodal Medical Transformer
for Incomplete Multimodal Learning of Brain Tumor Segmentation", MICCAI 2022, pp. 107-117), one of the
comparison baselines in MDSFD-Net (Jia et al., Neural Networks 2026).

The published method: hybrid modality-specific encoders (a CNN followed by an intra-modal
transformer, one per modality), an inter-modal transformer over the concatenation of every
modality's tokens, a convolutional decoder, auxiliary regularizers (a separate decoder per
modality, trained on that modality's features alone), and random modality dropout during
training to simulate missing inputs.

Adapted for this project's ROI-tabular data: each modality's CNN stage becomes a dense tokenizer
(LayerNorm -> Linear -> reshape into `num_tokens` tokens), followed by the intra-modal transformer
over that modality's tokens; the inter-modal transformer then runs over all modalities' tokens
together, and the segmentation decoder becomes a classification head on the pooled result. The
auxiliary regularizers are kept as one auxiliary classification head per modality on that
modality's intra-modal output, with their losses added at weight `aux_weight`. Modality dropout
is not implemented: like every other baseline here, this assumes complete modalities.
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

sys.path.append(str(P.DATA_LOADER))
sys.path.append(str(P.TRAINING))
sys.path.append(str(P.CLASSICAL_ML))

from dataloader import build_datasets_kfold
from train import get_label_config, VALID_LABEL_MODES, compute_metrics, save_confusion_matrix


def encoder_layers(dim, heads, depth, dropout_rate):
    layer = nn.TransformerEncoderLayer(
        d_model=dim, nhead=heads, dim_feedforward=dim * 4, dropout=dropout_rate,
        activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=depth)


class ModalityEncoder(nn.Module):
    """Tokenizer + intra-modal transformer for one modality."""

    def __init__(self, in_dim, num_tokens, dim, heads, depth, dropout_rate):
        super().__init__()
        self.num_tokens, self.dim = num_tokens, dim
        self.tokenize = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, num_tokens * dim))
        self.pos = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.intra = encoder_layers(dim, heads, depth, dropout_rate)

    def forward(self, x):
        tokens = self.tokenize(x).view(x.shape[0], self.num_tokens, self.dim) + self.pos
        return self.intra(tokens)


class MMFormer(nn.Module):
    def __init__(self, in_dims, num_classes, dim=64, heads=4, num_tokens=8, intra_depth=1,
                 inter_depth=2, dropout_rate=0.1):
        super().__init__()
        self.encoders = nn.ModuleList(
            ModalityEncoder(d, num_tokens, dim, heads, intra_depth, dropout_rate) for d in in_dims)
        self.modal_embed = nn.Parameter(torch.randn(len(in_dims), 1, dim) * 0.02)
        self.inter = encoder_layers(dim, heads, inter_depth, dropout_rate)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))
        self.aux_heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes)) for _ in in_dims)

    def forward(self, inputs):
        intra = [enc(x) for enc, x in zip(self.encoders, inputs)]
        aux_logits = [head(t.mean(dim=1)) for head, t in zip(self.aux_heads, intra)]
        tokens = torch.cat([t + self.modal_embed[i] for i, t in enumerate(intra)], dim=1)
        fused = self.inter(tokens).mean(dim=1)
        return self.head(fused), aux_logits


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
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "mmformer"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num_tokens", type=int, default=8)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--aux_weight", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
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

    model = MMFormer(in_dims, num_classes, dim=args.dim, heads=args.heads,
                     num_tokens=args.num_tokens, dropout_rate=args.dropout_rate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_train = y_tr.shape[0]
    best_val_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, args.batch_size):
            idx = perm[start:start + args.batch_size]
            if idx.shape[0] < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits, aux = model([m[idx] for m in x_tr])
            loss = F.cross_entropy(logits, y_tr[idx])
            loss = loss + args.aux_weight * sum(F.cross_entropy(a, y_tr[idx]) for a in aux)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(x_va)[0].argmax(1) == y_va).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.softmax(model(x_va)[0], dim=1).cpu().numpy()
        test_prob = torch.softmax(model(x_te)[0], dim=1).cpu().numpy()
    val_pred, test_pred = val_prob.argmax(1), test_prob.argmax(1)
    y_va_np, y_te_np = y_va.cpu().numpy(), y_te.cpu().numpy()

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"mmformer_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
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
