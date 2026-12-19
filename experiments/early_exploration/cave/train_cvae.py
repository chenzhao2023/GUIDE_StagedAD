"""Train CausalFeatureReconstructor (CAVE) independently on one dataset.

CVAE is trained purely on reconstruction — it has no knowledge of the UDD
classifier. After training, the checkpoint is used at inference time in
evaluate_cvae_ablation.ipynb to reconstruct missing PET or MRI features
before passing them to a pre-trained UDD model.

The training split is determined by --seed, which must match the UDD training
run so both models see the same training samples.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append("/app/data_loader")
sys.path.append("/app/model/UDD/v3")
sys.path.append("/app/training_framework/main_model")

from dataloader import build_dataloaders, build_dataloaders_kfold
from CAVE import CausalFeatureReconstructor
from train import get_label_config, VALID_LABEL_MODES


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


def train_one_epoch(model, loader, optimizer, device, drop_pet_prob, drop_mri_prob, beta, gamma):
    model.train()
    recon_meter = AverageMeter()
    kl_meter = AverageMeter()
    total_meter = AverageMeter()

    for batch in loader:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)
        n = pet.size(0)

        # Randomly drop modalities from the condition to train all combinations:
        #   clinical only, clinical+pet, clinical+mri, clinical+pet+mri
        pet_in_cond = torch.rand(1).item() > drop_pet_prob
        mri_in_cond = torch.rand(1).item() > drop_mri_prob

        _, losses = model(
            pet, clin, cmask, mri,
            pet_in_condition=pet_in_cond,
            mri_in_condition=mri_in_cond,
        )
        loss = model.compute_loss(losses, beta=beta, gamma=gamma)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        recon = sum(v for k, v in losses.items() if "recon" in k)
        kl = sum(v for k, v in losses.items() if "kl" in k)
        total_meter.update(loss.item(), n)
        recon_meter.update(recon.item(), n)
        kl_meter.update(kl.item(), n)

    return {"total": total_meter.avg, "recon": recon_meter.avg, "kl": kl_meter.avg}


def _r2(pred: torch.Tensor, true: torch.Tensor) -> float:
    ss_res = ((true - pred) ** 2).sum()
    ss_tot = ((true - true.mean(dim=0, keepdim=True)) ** 2).sum()
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate PET reconstruction quality on held-out data.

    Two scenarios match the ablation:
      - clinical+mri → reconstruct PET
      - clinical only → reconstruct PET
    """
    model.eval()
    pet_cos_clin_mri, pet_cos_clin = [], []
    pet_preds, pet_targets = [], []

    for batch in loader:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)

        # Reconstruct PET from clinical+MRI
        out = model.reconstruct(clin, cmask, pet_features=None, mri_features=mri)
        pet_cos_clin_mri.append(F.cosine_similarity(out["pet"], pet).mean().item())
        pet_preds.append(out["pet"].cpu())
        pet_targets.append(pet.cpu())

        # Reconstruct PET from clinical only
        out = model.reconstruct(clin, cmask, pet_features=None, mri_features=None)
        pet_cos_clin.append(F.cosine_similarity(out["pet"], pet).mean().item())

    pet_pred_all = torch.cat(pet_preds)
    pet_true_all = torch.cat(pet_targets)

    return {
        "pet_cos(clin+mri)": float(np.mean(pet_cos_clin_mri)),
        "pet_r2(clin+mri)":  _r2(pet_pred_all, pet_true_all),
        "pet_cos(clin)":     float(np.mean(pet_cos_clin)),
    }


def save_history(history, path):
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl"])
    parser.add_argument("--label_mode", type=str, default="Multiclass", choices=VALID_LABEL_MODES,
        help="Diagnosis task the CVAE's training population should match. Must be the "
             "same label_mode used for the UDD checkpoint it will pair with, since "
             "Binary_AD/Binary_MCI drop a third class and change which samples are seen.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Package directory (same convention as train.py --data_dir).",
    )
    # Legacy ADNI paths (used only when --data_dir is not set)
    parser.add_argument("--pet_csv",      type=Path,
        default=Path("/app/data_loader/data_check_output_log/pet_features_clean.csv"))
    parser.add_argument("--clinical_csv", type=Path,
        default=Path("/app/data_loader/data_check_output_log/clinical_features_clean.csv"))
    parser.add_argument("--mapping_csv",  type=Path,
        default=Path("/app/data_loader/data_check_output_log/image_data_id_subject_visit_mapping_clean.csv"))

    parser.add_argument("--output_dir", type=Path,
        default=Path("/app/training_log/cvae_checkpoints"))
    parser.add_argument("--n_splits", type=int, default=5,
        help="Number of folds for K-fold CV.")
    parser.add_argument("--fold", type=int, default=-1,
        help="Fold index (0 to n_splits-1). -1 = original single 70/20/10 split. "
             "Must match the UDD checkpoint's --fold for the train/val/test split "
             "to be identical between the two models.")

    parser.add_argument("--epochs",      type=int,   default=300)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--weight_decay",type=float, default=1e-5)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--num_workers", type=int,   default=0)
    parser.add_argument("--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--latent_dim",  type=int,   default=64)
    parser.add_argument("--hidden_dim",  type=int,   default=256)
    parser.add_argument("--dropout",     type=float, default=0.1)
    parser.add_argument("--beta",        type=float, default=1.0,
        help="KL divergence weight.")
    parser.add_argument("--gamma",       type=float, default=0.1,
        help="Decoupling regularization weight.")
    parser.add_argument("--drop_pet_prob", type=float, default=0.4,
        help="Probability of excluding PET from condition during training.")
    parser.add_argument("--drop_mri_prob", type=float, default=0.4,
        help="Probability of excluding MRI from condition during training.")
    parser.add_argument("--normalize", action="store_true",
        help="Z-score normalize features via dataloader (must match the UDD training setting).")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    # Labels aren't used by CVAE itself, but build_dataloaders needs label_map
    # to pick the sample population and split — must match the UDD checkpoint's
    # label_mode (Binary_AD/Binary_MCI drop a third class from the population).
    label_map = get_label_config(args.label_mode)["label_map"]

    loader_kwargs = dict(
        label_map=label_map,
        dataset=args.dataset,
        normalize=args.normalize,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        pet_csv=args.pet_csv,
        clinical_csv=args.clinical_csv,
        mapping_csv=args.mapping_csv,
        data_dir=args.data_dir,
    )
    if args.fold >= 0:
        _, subsets, loaders, _ = build_dataloaders_kfold(
            n_splits=args.n_splits,
            fold=args.fold,
            **loader_kwargs,
        )
    else:
        _, subsets, loaders, _ = build_dataloaders(**loader_kwargs)

    sample = next(iter(loaders["train"]))
    pet_dim  = sample["pet_features"].shape[1]
    clin_dim = sample["clinical_features"].shape[1]
    mri_dim  = sample["mri_aseg_features"].shape[1]

    model = CausalFeatureReconstructor(
        pet_dim=pet_dim,
        clinical_dim=clin_dim,
        mri_dim=mri_dim,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.output_dir / "best_cvae.pt"
    history_path   = args.output_dir / "cvae_training_history.csv"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Dataset:    {args.dataset}")
    if args.fold >= 0:
        print(f"K-Fold CV:  fold {args.fold}/{args.n_splits}")
    else:
        print("Split:      single 70/20/10")
    print(f"Label mode: {args.label_mode} | classes={sorted(label_map, key=label_map.get)}")
    print(f"Dims:       PET={pet_dim}, clinical={clin_dim}, MRI={mri_dim}")
    print(f"Parameters: {n_params:,}")
    print(f"Train/Val/Test: {len(subsets['train'])}/{len(subsets['val'])}/{len(subsets['test'])}")
    print(f"Device:     {device}")

    best_val_cos = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model, loaders["train"], optimizer, device,
            args.drop_pet_prob, args.drop_mri_prob,
            args.beta, args.gamma,
        )
        val_metrics = evaluate(model, loaders["val"], device)

        # Use mean of the four cosine scores as the checkpoint criterion
        mean_cos = float(np.mean([v for k, v in val_metrics.items() if "cos" in k]))

        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **val_metrics}
        history.append(row)

        if mean_cos > best_val_cos:
            best_val_cos = mean_cos
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "pet_dim": pet_dim,
                "clinical_dim": clin_dim,
                "mri_dim": mri_dim,
                "val_metrics": val_metrics,
            }, best_ckpt_path)

        if epoch <= 3 or epoch % 20 == 0:
            print(
                f"Epoch {epoch:04d} | "
                f"loss={train_metrics['total']:.4f} | "
                f"pet_cos(clin+mri)={val_metrics['pet_cos(clin+mri)']:.4f} | "
                f"pet_r2={val_metrics['pet_r2(clin+mri)']:.4f} | "
                f"pet_cos(clin)={val_metrics['pet_cos(clin)']:.4f}"
            )

    save_history(history, history_path)

    print("=" * 60)
    print(f"Best val mean cosine: {best_val_cos:.4f}")
    print(f"Saved checkpoint: {best_ckpt_path}")
    print(f"Saved history:    {history_path}")


if __name__ == "__main__":
    main()
