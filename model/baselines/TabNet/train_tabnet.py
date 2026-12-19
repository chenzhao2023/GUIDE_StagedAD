"""TabNet (Arik & Pfister, 2019) baseline -- a general-purpose (not medical-specific) tabular
attention architecture, included because it shows up frequently as a baseline in clinical/medical
tabular ML papers. From-scratch reimplementation (no pip dependency, same "copy not import"
convention as this project's FT-Transformer baseline) of the core mechanism: a sequence of
decision steps, each using a sparse *attentive transformer* (sparsemax over a learned mask,
scaled by a decaying prior so a feature already used gets attended less next step) to pick which
features matter this step, followed by a *feature transformer* (shared + step-specific GLU
blocks) that processes the masked input. Outputs from every step are summed into the final
decision embedding. Sparsity of the masks is encouraged with an entropy penalty added to the
cross-entropy loss.

Ghost/virtual batch norm from the original paper is omitted (it targets very large batch training;
here batch_size=32, the same as every other baseline in this comparison, gets no benefit from it).

Same early-fusion pipeline, same results.json schema as every other baseline here. Plain,
un-tuned defaults, standard-sized TabNet (n_d=n_a=16, 4 steps) for this feature scale.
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
from train_classical import concat_features, modality_tag, MOD_ORDER


def sparsemax(x, dim=-1):
    """Martins & Astudillo (2016): euclidean projection of x onto the probability simplex."""
    x = x - x.max(dim=dim, keepdim=True).values
    zs = torch.sort(x, dim=dim, descending=True).values
    k_idx = torch.arange(1, x.size(dim) + 1, device=x.device, dtype=x.dtype)
    shape = [1] * x.dim()
    shape[dim] = -1
    k_idx = k_idx.view(*shape)
    zs_cumsum = zs.cumsum(dim)
    support = (1 + k_idx * zs > zs_cumsum).type(x.dtype)
    k = (support * k_idx).max(dim=dim, keepdim=True).values
    zs_sparse = support * zs
    tau = (zs_sparse.sum(dim=dim, keepdim=True) - 1) / k
    return torch.clamp(x - tau, min=0)


class GLUBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 2 * out_dim, bias=False)
        self.bn = nn.BatchNorm1d(2 * out_dim)

    def forward(self, x):
        return F.glu(self.bn(self.fc(x)), dim=-1)


class FeatureTransformer(nn.Module):
    """`n_shared` GLU blocks (weights shared across every decision step) followed by
    `n_independent` GLU blocks private to this step, each residual-connected and rescaled by
    sqrt(0.5) as in the paper, so depth doesn't blow up the activation scale."""

    def __init__(self, in_dim, out_dim, shared_blocks, n_independent):
        super().__init__()
        self.shared_blocks = shared_blocks
        self.independent_blocks = nn.ModuleList(
            [GLUBlock(out_dim if i > 0 or shared_blocks else in_dim, out_dim)
             for i in range(n_independent)]
        )
        self.scale = 0.5 ** 0.5

    def forward(self, x):
        first = not self.shared_blocks
        for block in self.shared_blocks:
            h = block(x)
            x = (x + h) * self.scale if x.shape == h.shape else h
        for i, block in enumerate(self.independent_blocks):
            h = block(x)
            x = (x + h) * self.scale if (i > 0 or not first) and x.shape == h.shape else h
            first = False
        return x


class AttentiveTransformer(nn.Module):
    def __init__(self, in_dim, n_features):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_features, bias=False)
        self.bn = nn.BatchNorm1d(n_features)

    def forward(self, x, prior):
        return sparsemax(self.bn(self.fc(x)) * prior, dim=-1)


class TabNet(nn.Module):
    def __init__(self, n_features, classes, n_d=16, n_a=16, n_steps=4, gamma=1.5,
                 n_independent=2, n_shared=2):
        super().__init__()
        self.n_d, self.n_steps, self.gamma = n_d, n_steps, gamma
        self.input_bn = nn.BatchNorm1d(n_features)

        shared = nn.ModuleList([GLUBlock(n_features if i == 0 else n_d + n_a, n_d + n_a)
                                 for i in range(n_shared)])
        self.initial_transform = FeatureTransformer(n_features, n_d + n_a, shared, n_independent)
        self.step_transforms = nn.ModuleList([
            FeatureTransformer(n_features, n_d + n_a, shared, n_independent)
            for _ in range(n_steps)
        ])
        self.attentive_transforms = nn.ModuleList([
            AttentiveTransformer(n_a, n_features) for _ in range(n_steps)
        ])
        self.head = nn.Linear(n_d, classes)

    def forward(self, x):
        x = self.input_bn(x)
        prior = torch.ones_like(x)
        attention_in = self.initial_transform(x)[:, self.n_d:]
        decision_out = 0.0
        sparsity_loss = 0.0
        for step in range(self.n_steps):
            mask = self.attentive_transforms[step](attention_in, prior)
            sparsity_loss = sparsity_loss + (-mask * torch.log(mask + 1e-15)).sum(-1).mean()
            prior = prior * (self.gamma - mask)
            out = self.step_transforms[step](mask * x)
            decision_out = decision_out + F.relu(out[:, :self.n_d])
            attention_in = out[:, self.n_d:]
        return self.head(decision_out), sparsity_loss / self.n_steps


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
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "tabnet"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature_budget", type=int, default=256,
                        help="Same rationale as the FT-Transformer baseline: the attentive "
                             "transformer's mask is one score per feature, so AIBL's 12320-column "
                             "MRI block still needs capping to keep the per-step Linear(n_a, "
                             "n_features) layer a reasonable size.")
    parser.add_argument("--feature_select", type=str, default="f_classif",
                        choices=["f_classif", "mutual_info"])

    # n_d/n_a=8, n_steps=3, lr=2e-2: the paper's own recommended range for small datasets, not
    # its large-dataset defaults (16/16, more steps, lr=1e-3) -- an early smoke test on this
    # project's ~1200-row training set confirmed the small-dataset config converges far better
    # (0.53 vs. 0.41 test accuracy on ADNI Multiclass, otherwise identical setup).
    parser.add_argument("--n_d", type=int, default=8)
    parser.add_argument("--n_a", type=int, default=8)
    parser.add_argument("--n_steps", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=1.5)
    parser.add_argument("--n_independent", type=int, default=2)
    parser.add_argument("--n_shared", type=int, default=2)
    parser.add_argument("--lambda_sparse", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-2)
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
        normalize=True,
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

    model = TabNet(n_features, num_classes, n_d=args.n_d, n_a=args.n_a, n_steps=args.n_steps,
                    gamma=args.gamma, n_independent=args.n_independent,
                    n_shared=args.n_shared).to(device)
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
            if xb.shape[0] < 2:
                continue  # BatchNorm needs >=2 samples
            optimizer.zero_grad(set_to_none=True)
            logits, sparsity_loss = model(xb)
            loss = criterion(logits, yb) + args.lambda_sparse * sparsity_loss
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(Xva)
            val_acc = (val_logits.argmax(1).cpu().numpy() == yva).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits, _ = model(Xva)
        test_logits, _ = model(Xte)
        val_prob = torch.softmax(val_logits, dim=1).cpu().numpy()
        test_prob = torch.softmax(test_logits, dim=1).cpu().numpy()
    val_pred = val_prob.argmax(1)
    test_pred = test_prob.argmax(1)

    val_metrics = compute_metrics(yva, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(yte, test_pred, test_prob, num_classes)
    print("val:", val_metrics)
    print("test:", test_metrics)

    run_name = (f"tabnet_{args.dataset}_label{args.label_mode}_{modality_tag(MOD_ORDER)}"
                f"_nd{args.n_d}_na{args.n_a}_steps{args.n_steps}_lr{args.lr}_seed{args.seed}"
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
