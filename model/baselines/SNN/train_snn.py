"""Self-Normalizing Network (Klambauer et al., 2017) baseline -- the one architecture in this
comparison actually marketed for exactly this kind of data: small-sample, noisy biomedical/
genomics tabular data. Same MLP shape as model/baselines/MLP/train_mlp.py, but SELU activations +
AlphaDropout (which preserves the self-normalizing mean/variance property that regular Dropout
would destroy) + LeCun-normal init, and no BatchNorm/LayerNorm anywhere -- the self-normalizing
property is supposed to replace the need for it, given already-standardized inputs (this project's
--normalize already does that).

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


def lecun_normal_(weight):
    fan_in = weight.shape[1]
    nn.init.normal_(weight, mean=0.0, std=(1.0 / fan_in) ** 0.5)


class SNN(nn.Module):
    def __init__(self, n_features, classes, hidden=128, depth=3, alpha_dropout_rate=0.05):
        super().__init__()
        layers = []
        in_dim = n_features
        for _ in range(depth):
            linear = nn.Linear(in_dim, hidden)
            lecun_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers += [linear, nn.SELU(), nn.AlphaDropout(alpha_dropout_rate)]
            in_dim = hidden
        head = nn.Linear(in_dim, classes)
        lecun_normal_(head.weight)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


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
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "snn"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--alpha_dropout_rate", type=float, default=0.05)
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

    model = SNN(n_features, num_classes, hidden=args.hidden, depth=args.depth,
                alpha_dropout_rate=args.alpha_dropout_rate).to(device)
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

    run_name = (f"snn_{args.dataset}_label{args.label_mode}_{modality_tag(MOD_ORDER)}"
                f"_h{args.hidden}_depth{args.depth}_lr{args.lr}_seed{args.seed}_fold{args.fold}")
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
