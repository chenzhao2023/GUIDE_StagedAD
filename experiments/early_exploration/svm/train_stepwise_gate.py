"""Train StepwiseGate for one UDD fold checkpoint.

Trains two independent linear gates:
    gate_clin2mri — after clinical-only: stop or acquire MRI?
    gate_mri2pet  — after clinical+MRI:  stop or acquire PET?

Self-supervised labels: current prediction wrong → 1 (continue), correct → 0 (stop).

Output (written to --output_dir):
    gate_clin2mri_<ckpt_dir_name>.pt
    gate_mri2pet_<ckpt_dir_name>.pt

Usage — single fold:
    python train_stepwise_gate.py \\
        --ckpt_dir /app/training_log/checkpoints_models_norm_fold/<fold_dir> \\
        --output_dir /app/training_log/gates

Usage — all folds with a common prefix:
    python train_stepwise_gate.py \\
        --run_prefix v2_adni_labelBinary_..._seed42 \\
        --n_folds 5 \\
        --output_dir /app/training_log/gates
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, "/app/model/UDD/v3")
sys.path.insert(0, "/app/data_loader")

import importlib

TabularTokenUDD        = importlib.import_module("UDD_tabular_token").TabularTokenUDD
StepwiseGate           = importlib.import_module("stepwise_gate").StepwiseGate
build_dataloaders_kfold = importlib.import_module("dataloader").build_dataloaders_kfold

_MASK_CLINICAL_ONLY = [False, True, False]
_MASK_CLINICAL_MRI  = [False, True, True]
_MASK_CLINICAL_PET  = [True,  True, False]
_MASK_ALL           = [True,  True, True]


# ── DS fusion helper ──────────────────────────────────────────────────────────

def ds_fuse(udd_model, evidence, mask):
    active = {}
    for i in range(3):
        if mask[i]:
            active[len(active)] = evidence[i] + 1
    alpha, u = udd_model.DS_Combin(active)
    probs = alpha / alpha.sum(dim=1, keepdim=True)
    return probs, u


@torch.no_grad()
def eval_fwd(udd_model, pet, clin, cmask, mri, mask):
    udd_model.eval()
    ev = udd_model.infer(pet, clin, cmask, mri, mask=mask)
    return ds_fuse(udd_model, ev, mask)


# ── feature collection ────────────────────────────────────────────────────────

@torch.no_grad()
def collect_features(udd_model, loader, device):
    """Run two cascade steps over the training set.

    Returns:
        X1, y1 : u from clinical-only / labels for gate_clin2mri  (N, 1), (N,)
        X2, y2 : u from clinical+MRI  / labels for gate_mri2pet   (N, 1), (N,)
    """
    udd_model.eval()

    X1, y1 = [], []
    X2, y2 = [], []

    for batch in loader:
        pet    = batch["pet_features"].to(device)
        clin   = batch["clinical_features"].to(device)
        cmask  = batch["clinical_missing_mask"].to(device)
        mri    = batch["mri_aseg_features"].to(device)
        labels = batch["label_code"].to(device)

        z_pet = torch.zeros_like(pet)
        z_mri = torch.zeros_like(mri)

        # Step 1: clinical only → u0 is the gate feature
        p0, u0 = eval_fwd(udd_model, z_pet, clin, cmask, z_mri, _MASK_CLINICAL_ONLY)
        wrong0 = (p0.argmax(1) != labels).float()

        # Step 2: clinical + MRI → u1 is the gate feature
        p1, u1 = eval_fwd(udd_model, z_pet, clin, cmask, mri,   _MASK_CLINICAL_MRI)
        wrong1 = (p1.argmax(1) != labels).float()

        X1.append(u0.cpu())   # (B, 1)
        y1.append(wrong0.cpu())
        X2.append(u1.cpu())   # (B, 1)
        y2.append(wrong1.cpu())

    return (torch.cat(X1), torch.cat(y1),
            torch.cat(X2), torch.cat(y2))


# ── gate training ─────────────────────────────────────────────────────────────

def train_gate(X: torch.Tensor, y: torch.Tensor,
               n_classes: int, epochs: int, lr: float,
               device: torch.device) -> StepwiseGate:
    gate = StepwiseGate(n_classes).to(device)
    X, y = X.to(device), y.to(device)

    # handle class imbalance
    n_pos = y.sum().item()
    n_neg = len(y) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer  = torch.optim.Adam(gate.parameters(), lr=lr)

    gate.train()
    for epoch in range(1, epochs + 1):
        logits = gate.linear(X).squeeze(1)
        loss   = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 50 == 0:
            with torch.no_grad():
                preds = (torch.sigmoid(logits) > 0.5).float()
                acc   = (preds == y).float().mean().item()
            print(f"  epoch {epoch:04d} | loss={loss.item():.4f} | acc={acc:.3f}")

    return gate


# ── per-fold entry point ──────────────────────────────────────────────────────

def train_one_fold(ckpt_dir: Path, epochs: int, lr: float,
                   output_dir: Path, device: torch.device):
    ckpt_path = ckpt_dir / "best_model.pt"
    if not ckpt_path.exists():
        print(f"  [skip] {ckpt_dir.name} — best_model.pt not found")
        return

    print(f"\n{'='*60}")
    print(f"Fold dir : {ckpt_dir.name}")

    ckpt      = torch.load(ckpt_path, map_location="cpu")
    args      = ckpt["args"]
    label_map = ckpt["label_map"]
    n_classes = len(set(label_map.values()))

    udd = TabularTokenUDD(
        classes           = n_classes,
        pet_dim           = ckpt["pet_dim"],
        clinical_dim      = ckpt["clinical_dim"],
        mri_dim           = ckpt["mri_dim"],
        dim               = args["dim"],
        depth             = args["depth"],
        heads             = args["heads"],
        num_tokens        = args["num_tokens"],
        lambda_epochs     = args["lambda_epochs"],
        dropout_rate      = args["dropout_rate"],
        attention_dropout = args["attention_dropout"],
    ).to(device)
    udd.load_state_dict(ckpt["model_state_dict"])
    udd.eval()

    loader_kwargs = dict(
        label_map  = label_map,
        batch_size = args["batch_size"],
        seed       = args["seed"],
        n_splits   = args["n_splits"],
        fold       = args["fold"],
        normalize  = args.get("normalize", False),
        dataset    = args.get("dataset", "adni"),
    )
    if args.get("pet_csv"):
        loader_kwargs["pet_csv"]      = Path(args["pet_csv"])
        loader_kwargs["clinical_csv"] = Path(args["clinical_csv"])
        loader_kwargs["mapping_csv"]  = Path(args["mapping_csv"])
    if args.get("data_dir"):
        loader_kwargs["data_dir"] = Path(args["data_dir"])

    _, _, loaders, _ = build_dataloaders_kfold(**loader_kwargs)
    train_loader = loaders["train"]

    print(f"UDD      : classes={n_classes}  fold={args['fold']}")
    print(f"Train set: {len(train_loader.dataset)} samples")

    print("\nCollecting cascade features ...")
    X1, y1, X2, y2 = collect_features(udd, train_loader, device)
    print(f"  gate_clin2mri — N={len(y1)}  continue={y1.mean():.1%}")
    print(f"  gate_mri2pet  — N={len(y2)}  continue={y2.mean():.1%}")

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = ckpt_dir.name

    print("\nTraining gate_clin2mri ...")
    g1 = train_gate(X1, y1, n_classes, epochs, lr, device)
    g1.save(output_dir / f"gate_clin2mri_{tag}.pt")

    print("\nTraining gate_mri2pet ...")
    g2 = train_gate(X2, y2, n_classes, epochs, lr, device)
    g2.save(output_dir / f"gate_mri2pet_{tag}.pt")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--ckpt_dir",   type=Path, default=None,
                   help="Single fold checkpoint directory.")
    p.add_argument("--ckpt_root",  type=Path,
                   default=Path("/app/training_log/checkpoints_models_norm_fold"))
    p.add_argument("--run_prefix", type=str,  default=None,
                   help="Common prefix of fold directory names (without _fold<N>).")
    p.add_argument("--n_folds",    type=int,  default=5)

    p.add_argument("--output_dir", type=Path,
                   default=Path("/app/training_log/gates"))
    p.add_argument("--epochs",     type=int,  default=200)
    p.add_argument("--lr",         type=float, default=0.01)
    p.add_argument("--device",     type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)

    if args.ckpt_dir is not None:
        train_one_fold(args.ckpt_dir, args.epochs, args.lr, args.output_dir, device)
    elif args.run_prefix is not None:
        for fold in range(args.n_folds):
            fold_dir = args.ckpt_root / f"{args.run_prefix}_fold{fold}"
            train_one_fold(fold_dir, args.epochs, args.lr, args.output_dir, device)
    else:
        print("Provide --ckpt_dir or --run_prefix.")
        raise SystemExit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
