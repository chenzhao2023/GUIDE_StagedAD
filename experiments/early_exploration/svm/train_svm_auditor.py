"""Train SVMAuditor for one or multiple UDD fold checkpoints.

Loads a trained TabularTokenUDD checkpoint, rebuilds the model, runs through
the training fold to collect I = [Δ(x), S_var, self_conf, neighbor_conf]
feature vectors, then fits and saves an SVMAuditor per fold.

The saved .pkl is written into the same directory as the UDD checkpoint:
    <ckpt_dir>/svm_auditor.pkl

Usage — single fold:
    python train_svm_auditor.py \\
        --ckpt_dir /app/training_log/checkpoints_models_norm_fold/v2_adni_labelBinary_..._fold0

Usage — all folds matching a prefix:
    python train_svm_auditor.py \\
        --ckpt_root /app/training_log/checkpoints_models_norm_fold \\
        --run_prefix v2_adni_labelBinary_clinical_mri_pet_dim64_depth2_heads4_tok4_lr0.00005_bs32_drop0.2_seed42 \\
        --n_folds 5
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/app/model/UDD/v3")
sys.path.insert(0, "/app/data_loader")

import importlib

TabularTokenUDD = importlib.import_module("UDD_tabular_token").TabularTokenUDD
SVMAuditor      = importlib.import_module("svm_auditor").SVMAuditor
build_dataloaders_kfold = importlib.import_module("dataloader").build_dataloaders_kfold


def train_one_fold(ckpt_dir: Path, n_mc: int, modalities: list[str], device: torch.device,
                   output_dir: Path | None = None):
    ckpt_path = ckpt_dir / "best_model.pt"
    if not ckpt_path.exists():
        print(f"  [skip] {ckpt_dir.name} — best_model.pt not found")
        return

    print(f"\n{'='*60}")
    print(f"Fold dir : {ckpt_dir.name}")

    # ── load checkpoint ───────────────────────────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt["args"]

    pet_dim      = ckpt["pet_dim"]
    clinical_dim = ckpt["clinical_dim"]
    mri_dim      = ckpt["mri_dim"]
    label_map    = ckpt["label_map"]
    n_classes    = len(set(label_map.values()))

    # ── rebuild UDD model ─────────────────────────────────────────────────────
    udd = TabularTokenUDD(
        classes           = n_classes,
        pet_dim           = pet_dim,
        clinical_dim      = clinical_dim,
        mri_dim           = mri_dim,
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

    print(f"UDD      : {sum(p.numel() for p in udd.parameters()):,} params  "
          f"classes={n_classes}  fold={args['fold']}")

    # ── build training dataloader ─────────────────────────────────────────────
    loader_kwargs = dict(
        label_map    = label_map,
        batch_size   = args["batch_size"],
        seed         = args["seed"],
        n_splits     = args["n_splits"],
        fold         = args["fold"],
        normalize    = args.get("normalize", False),
        dataset      = args.get("dataset", "adni"),
    )
    if args.get("pet_csv"):
        loader_kwargs["pet_csv"]      = Path(args["pet_csv"])
        loader_kwargs["clinical_csv"] = Path(args["clinical_csv"])
        loader_kwargs["mapping_csv"]  = Path(args["mapping_csv"])
    if args.get("data_dir"):
        loader_kwargs["data_dir"] = Path(args["data_dir"])

    _, _, loaders, _ = build_dataloaders_kfold(**loader_kwargs)
    train_loader = loaders["train"]
    print(f"Train set: {len(train_loader.dataset)} samples  "
          f"modalities audited: {modalities}")

    # ── fit SVM auditor ───────────────────────────────────────────────────────
    auditor = SVMAuditor(n_classes=n_classes, n_mc=n_mc)
    auditor.fit(udd, train_loader, device=device, modalities=modalities)

    # ── save ──────────────────────────────────────────────────────────────────
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / f"svm_{ckpt_dir.name}.pkl"
    else:
        save_path = ckpt_dir / "svm_auditor.pkl"
    auditor.save(save_path)


def parse_args():
    p = argparse.ArgumentParser()

    # single-fold mode
    p.add_argument("--ckpt_dir", type=Path, default=None,
                   help="Path to a single fold checkpoint directory.")

    # multi-fold mode
    p.add_argument("--ckpt_root", type=Path,
                   default=Path("/app/training_log/checkpoints_models_norm_fold"),
                   help="Root directory containing all fold checkpoints.")
    p.add_argument("--run_prefix", type=str, default=None,
                   help="Common prefix of fold directory names (without _fold<N>).")
    p.add_argument("--n_folds", type=int, default=5,
                   help="Number of folds to process (0 .. n_folds-1).")

    # auditor hyperparams
    p.add_argument("--n_mc", type=int, default=10,
                   help="K Monte Carlo dropout passes for S_var estimation.")
    p.add_argument("--modalities", type=str, default="mri,pet",
                   help="Comma-separated list of neighbour modalities to audit.")
    p.add_argument("--output_dir", type=Path, default=None,
                   help="If set, save .pkl files here instead of inside the checkpoint dir.")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)
    mods   = [m.strip() for m in args.modalities.split(",")]

    if args.ckpt_dir is not None:
        train_one_fold(args.ckpt_dir, args.n_mc, mods, device, args.output_dir)
    elif args.run_prefix is not None:
        for fold in range(args.n_folds):
            fold_dir = args.ckpt_root / f"{args.run_prefix}_fold{fold}"
            train_one_fold(fold_dir, args.n_mc, mods, device, args.output_dir)
    else:
        print("Provide either --ckpt_dir or --run_prefix.")
        raise SystemExit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
