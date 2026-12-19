"""FT-Transformer baseline (Gorishniy et al., 2021): every feature gets its own learned
embedding (token), a [CLS] token is prepended, a standard multi-head self-attention encoder
runs over the sequence, and the [CLS] token's output is classified.

Same early-fusion pipeline as /app/model/XGBoost/train_xgboost.py and
/app/model/ClassicalML/train_classical.py -- same dataloader.py splits, same concat_features
early-fusion vector, same metrics/confusion-matrix helpers, same results.json schema. Only the
estimator changes: this is the "plain deep learning" baseline UDD's own tokenizer (v8+) was
adapted from, evaluated on its own as a single-stream classifier -- no GJCA cross-modal
attention, no EDL/Dirichlet evidence, no Dempster-Shafer fusion, no missing-modality handling.
Plain softmax + cross-entropy, like a specific answer to "is UDD's added machinery earning its
keep over the tokenizer idea alone?"

Plain, un-tuned defaults -- same spirit as every other baseline here.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.append("/app/data_loader")
sys.path.append("/app/training_framework/main_model")
sys.path.append("/app/model/ClassicalML")

from dataloader import build_datasets_kfold
from train import get_label_config, VALID_LABEL_MODES, compute_metrics, save_confusion_matrix
from train_classical import concat_features, modality_tag, MOD_ORDER


class FeatureTokenizer(nn.Module):
    """One learned embedding per feature: t_j = x_j * W_j + b_j. Verbatim construction from
    model/UDD/v8's FeatureTokenizer, copied rather than imported so this baseline has no
    dependency on the UDD package it is being compared against."""

    def __init__(self, n_features, dim, dropout_rate):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, dim))
        self.bias = nn.Parameter(torch.empty(n_features, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)
        self.token_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        return self.dropout(self.token_norm(tokens))


class FTTransformer(nn.Module):
    def __init__(self, n_features, classes, dim=64, depth=3, heads=4, dropout_rate=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, dim, dropout_rate)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout_rate, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x):
        tokens = self.tokenizer(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        encoded = self.encoder(tokens)
        return self.head(encoded[:, 0])


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    parser.add_argument("--output_dir", type=Path, default=Path("/app/training_log/ft_transformer"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--feature_budget", type=int, default=None,
                        help="Keep only this many PET and MRI columns, chosen on the training "
                             "rows. One token per feature means attention cost grows with the "
                             "square of the feature count, and AIBL's MRI block alone is 12320 "
                             "columns -- without a budget this OOMs. Same mechanism as UDD v8+'s "
                             "--feature_budget.")
    parser.add_argument("--feature_select", type=str, default="f_classif",
                        choices=["f_classif", "mutual_info"])
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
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
    label_map = label_config["label_map"]
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    ds, subsets, split_info = build_datasets_kfold(
        label_map=label_map, n_splits=args.n_splits, fold=args.fold, seed=args.seed,
        dataset=args.dataset, data_dir=args.data_dir,
        pet_csv=args.pet_csv, clinical_csv=args.clinical_csv, mapping_csv=args.mapping_csv,
        normalize=True,  # unlike the tree/kernel baselines, a transformer needs scaled inputs
        feature_budget=args.feature_budget, feature_select=args.feature_select,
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

    model = FTTransformer(n_features, num_classes, dim=args.dim, depth=args.depth,
                           heads=args.heads, dropout_rate=args.dropout_rate).to(device)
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
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(Xva)
            val_pred = val_logits.argmax(1).cpu().numpy()
            val_acc = (val_pred == yva).mean()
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

    run_name = (f"fttransformer_{args.dataset}_label{args.label_mode}_{modality_tag(MOD_ORDER)}"
                f"_dim{args.dim}_depth{args.depth}_heads{args.heads}_lr{args.lr}_seed{args.seed}"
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
