"""Fit the v2 acquisition gates against a frozen UDD checkpoint.

Two gates per checkpoint, same cascade positions as v1:
    gate_clin2mri  clinical only      -> should we acquire MRI?
    gate_mri2pet   clinical + MRI     -> should we acquire PET?

The label is the substantive change from v1. v1 asked "is the current prediction wrong?",
which sends hopeless cases for expensive scans. v2 asks "**would the next modality fix it?**":

    continue = currently wrong  AND  right after adding the modality

Samples that are already right (a scan is unnecessary) and samples that stay wrong either way
(a scan is futile) both get label 0. Only the subjects a scan actually rescues get label 1 —
which is exactly the population the acquisition policy should be spending on.

v1 gates are untouched; these are written alongside them as gates_v2_*.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.append(str(P.DATA_LOADER))
sys.path.insert(0, str(P.GUIDE_MODEL))
sys.path.insert(0, str(P.TRAINING))

import importlib

from dataloader import build_dataloaders_kfold
from gate_v2 import GateV2, build_gate_features, N_FEATURES

TabularTokenUDD = importlib.import_module("UDD_tabular_token").TabularTokenUDD

MASK_CLINICAL = [False, True, False]
MASK_CLIN_MRI = [False, True, True]
MASK_ALL = [True, True, True]


@torch.no_grad()
def forward_with_views(udd, pet, clin, cmask, mri, mask):
    """Fused probabilities and uncertainty, plus each view's own uncertainty.

    Per-view uncertainty for an inactive view is 1.0 — the value an all-ones Dirichlet gives,
    i.e. total ignorance — so an unacquired modality reads the same way everywhere.
    """
    evidence = udd.infer(pet, clin, cmask, mri, mask=mask)
    n_classes = udd.classes

    per_view = {}
    for idx, name in enumerate(("pet", "clinical", "mri")):
        if mask[idx]:
            alpha = evidence[idx] + 1
            per_view[name] = (n_classes / alpha.sum(dim=1)).view(-1)
        else:
            per_view[name] = torch.ones(clin.shape[0], device=clin.device)

    active = {}
    for view in range(3):
        if mask[view]:
            active[len(active)] = evidence[view] + 1
    alpha, uncertainty = udd.DS_Combin(active)
    probs = alpha / alpha.sum(dim=1, keepdim=True)
    return probs, uncertainty.view(-1), per_view


@torch.no_grad()
def collect(udd, loader, device):
    """Build (features, labels) for both cascade steps over one split."""
    udd.eval()
    out = {"c2m": ([], []), "m2p": ([], [])}
    stats = {"c2m": [0, 0, 0], "m2p": [0, 0, 0]}   # [already right, rescued, hopeless]

    for batch in loader:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)
        labels = batch["label_code"].to(device)
        zero_pet, zero_mri = torch.zeros_like(pet), torch.zeros_like(mri)

        p0, u0, v0 = forward_with_views(udd, zero_pet, clin, cmask, zero_mri, MASK_CLINICAL)
        p1, u1, v1 = forward_with_views(udd, zero_pet, clin, cmask, mri, MASK_CLIN_MRI)
        p2, _, _ = forward_with_views(udd, pet, clin, cmask, mri, MASK_ALL)

        right0 = p0.argmax(1) == labels
        right1 = p1.argmax(1) == labels
        right2 = p2.argmax(1) == labels

        # Acquiring pays off only where the extra modality turns a wrong answer right.
        for key, right_now, right_next, feats in [
            ("c2m", right0, right1, build_gate_features(p0, u0, v0)),
            ("m2p", right1, right2, build_gate_features(p1, u1, v1)),
        ]:
            y = ((~right_now) & right_next).float()
            out[key][0].append(feats.cpu())
            out[key][1].append(y.cpu())
            stats[key][0] += int(right_now.sum())
            stats[key][1] += int(((~right_now) & right_next).sum())
            stats[key][2] += int(((~right_now) & (~right_next)).sum())

    return ({k: (torch.cat(v[0]), torch.cat(v[1])) for k, v in out.items()}, stats)


def train_gate(X, y, n_classes, epochs, lr, device):
    gate = GateV2(n_classes).to(device)
    X, y = X.to(device), y.to(device)
    gate.fit_scaler(X)

    n_pos = float(y.sum())
    n_neg = len(y) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr)

    gate.train()
    for epoch in range(1, epochs + 1):
        logits = gate.linear(gate._scale(X)).squeeze(1)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    gate.eval()
    with torch.no_grad():
        probs = gate(X)
        acc = float(((probs > 0.5).float() == y).float().mean())
        spread = float(probs.max() - probs.min())
    return gate, {"train_acc": acc, "output_spread": spread,
                  "positive_rate": float(y.mean()), "loss": float(loss)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt_dir / "best_model.pt", map_location="cpu", weights_only=False)
    margs = ckpt["args"]

    udd = TabularTokenUDD(
        classes=len(ckpt["class_ids"]),
        pet_dim=ckpt["pet_dim"], clinical_dim=ckpt["clinical_dim"], mri_dim=ckpt["mri_dim"],
        dim=margs["dim"], depth=margs["depth"], heads=margs["heads"],
        num_tokens=margs["num_tokens"],
        lambda_epochs=margs.get("lambda_epochs", 50),
        dropout_rate=margs.get("dropout_rate", 0.1),
        attention_dropout=margs.get("attention_dropout", 0.1),
    ).to(device)
    udd.load_state_dict(ckpt["model_state_dict"])
    udd.eval()

    _, _, loaders, split_info = build_dataloaders_kfold(
        label_map=ckpt["label_map"], n_splits=margs["n_splits"], fold=margs["fold"],
        dataset=margs["dataset"],
        data_dir=Path(margs["data_dir"]) if margs.get("data_dir") else None,
        batch_size=margs.get("batch_size", 32), shuffle_train=False, seed=margs["seed"],
        normalize=margs.get("normalize", False),
    )
    stored = ckpt["split_info"]["subject_sets"]
    for split in ("train", "val", "test"):
        assert set(stored[split]) == set(split_info["subject_sets"][split]), \
            f"split mismatch on {split} — gate would be fitted on the wrong data"

    data, stats = collect(udd, loaders["train"], device)
    n_classes = len(ckpt["class_ids"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{args.ckpt_dir.name}")
    for key, gate_name in [("c2m", "gate_clin2mri"), ("m2p", "gate_mri2pet")]:
        X, y = data[key]
        already, rescued, hopeless = stats[key]
        gate, info = train_gate(X, y, n_classes, args.epochs, args.lr, device)
        path = args.output_dir / f"{gate_name}_v2_{args.ckpt_dir.name}.pt"
        gate.save(path, extra={"train_stats": info, "label_counts":
                               {"already_right": already, "rescued": rescued,
                                "hopeless": hopeless}})
        print(f"  {gate_name}: rescued={rescued} already_right={already} hopeless={hopeless} "
              f"| positive_rate={info['positive_rate']:.3f} "
              f"train_acc={info['train_acc']:.3f} spread={info['output_spread']:.3f}")


if __name__ == "__main__":
    main()
