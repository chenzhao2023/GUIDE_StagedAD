"""ResNet-style MLP baseline (Gorishniy et al., 2021 -- the paper's other reference
architecture, alongside FT-Transformer): stacked residual blocks of
[LayerNorm -> Linear -> GELU -> Dropout -> Linear -> Dropout] + skip connection. That paper's
finding was that this plain residual MLP often matches or beats attention-based tabular models
-- a direct reference point for whether FT-Transformer's (or UDD's GJCA) added complexity is
earning its keep here.

Same early-fusion pipeline, same results.json schema as every other baseline here. Plain,
un-tuned defaults.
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
from train_classical import concat_features, modality_tag, MOD_ORDER


class ResBlock(nn.Module):
    def __init__(self, dim, hidden, dropout_rate):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden, dim), nn.Dropout(dropout_rate),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))


class ResNetMLP(nn.Module):
    def __init__(self, n_features, classes, dim=128, hidden=256, depth=4, dropout_rate=0.2):
        super().__init__()
        self.input_proj = nn.Linear(n_features, dim)
        self.blocks = nn.ModuleList([ResBlock(dim, hidden, dropout_rate) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "resnet"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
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
    label_map = label_config["label_map"]
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    ds, subsets, split_info = build_datasets_kfold(
        label_map=label_map, n_splits=args.n_splits, fold=args.fold, seed=args.seed,
        dataset=args.dataset, data_dir=args.data_dir,
        pet_csv=args.pet_csv, clinical_csv=args.clinical_csv, mapping_csv=args.mapping_csv,
        normalize=True,
    )
    train_idx, val_idx, test_idx = subsets["train"].indices, subsets["val"].indices, subsets["test"].indices
    X_train, y_train = concat_features(ds, train_idx, MOD_ORDER)
    X_val, y_val = concat_features(ds, val_idx, MOD_ORDER)
    X_test, y_test = concat_features(ds, test_idx, MOD_ORDER)
    n_features = X_train.shape[1]

    print(f"Dataset: {args.dataset} | label_mode: {args.label_mode} | fold: {args.fold}")
    print(f"Feature dim: {n_features} | Train/Val/Test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    Xva = torch.tensor(X_val, dtype=torch.float32, device=device)
    yva = y_val
    Xte = torch.tensor(X_test, dtype=torch.float32, device=device)
    yte = y_test

    model = ResNetMLP(n_features, num_classes, dim=args.dim, hidden=args.hidden,
                       depth=args.depth, dropout_rate=args.dropout_rate).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    n_train = Xtr.shape[0]
    best_val_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, args.batch_size):
            idx = perm[start:start + args.batch_size]
            xb = Xtr[idx].to(device)
            yb = ytr[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(Xva).argmax(1).cpu().numpy() == yva).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.softmax(model(Xva), dim=1).cpu().numpy()
        test_prob = torch.softmax(model(Xte), dim=1).cpu().numpy()
    val_pred = val_prob.argmax(1)
    test_pred = test_prob.argmax(1)

    val_metrics = compute_metrics(yva, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(yte, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"resnet_{args.dataset}_label{args.label_mode}_{modality_tag(MOD_ORDER)}"
                f"_dim{args.dim}_h{args.hidden}_depth{args.depth}_lr{args.lr}_seed{args.seed}"
                f"_fold{args.fold}")
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "results.json").open("w") as f:
        json.dump({
            "dataset": args.dataset, "label_mode": args.label_mode, "fold": args.fold,
            "class_names": class_names, "feature_dim": int(n_features),
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            "val": val_metrics, "test": test_metrics,
        }, f, indent=2)
    save_confusion_matrix(yva, val_pred, class_names, class_ids, run_dir / "val_confusion_matrix.csv")
    save_confusion_matrix(yte, test_pred, class_names, class_ids, run_dir / "test_confusion_matrix.csv")
    print(f"Saved results: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
