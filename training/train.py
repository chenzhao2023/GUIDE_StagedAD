"""Train the conservative tabular-token UDD model on ADNI features."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path
import argparse
import csv
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

# Local imports. Keep paths explicit so the script can run from /app.
import importlib

sys.path.append(str(P.DATA_LOADER))

from dataloader import build_dataloaders, build_dataloaders_kfold


VALID_MODALITIES = ("pet", "clinical", "mri")
VALID_LABEL_MODES = ("Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD")


class AverageMeter:
    """Track a running average such as epoch loss."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def set_seed(seed):
    """Make data splitting and model initialization reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_modalities(modalities):
    """Parse a comma-separated modality list into the UDD [PET, clinical, MRI] mask."""
    selected = tuple(part.strip().lower() for part in modalities.split(",") if part.strip())
    invalid = sorted(set(selected) - set(VALID_MODALITIES))
    if invalid:
        raise ValueError(f"Invalid modalities: {invalid}. Valid values: {VALID_MODALITIES}")
    if not selected:
        raise ValueError("At least one modality must be selected.")

    mask = ["pet" in selected, "clinical" in selected, "mri" in selected]
    canonical_name = "+".join(modality for modality in VALID_MODALITIES if modality in selected)
    file_name = canonical_name.replace("+", "_")
    return selected, mask, canonical_name, file_name


def get_label_config(label_mode):
    """Return label mapping and display names for the selected diagnosis task.

    The three binary tasks each keep exactly two diagnoses and DROP the third —
    they are not merges. dataloader._filter_by_label_map removes the excluded
    class before the train/val/test indices are computed, so a dropped class
    never reaches any split.

    Naming: Binary_AD and Binary_MCI take CN as the implied negative class, so
    only the positive class appears in the name. Binary_MCI_AD has no CN at all,
    so both classes are named, in label_map order (MCI = 0, AD = 1).

    This is the single definition — train_v7.py, train_crossdataset.py and
    train_crossdataset_v2.py import it from here rather than keeping copies.
    Four near-identical copies previously existed, which is how the calibration
    metrics added to compute_metrics silently failed to reach train_v7.py.
    """
    if label_mode == "Multiclass":
        return {
            "label_map": {"CN": 0, "MCI": 1, "AD": 2},
            "class_names": ["CN", "MCI", "AD"],
            "class_ids": [0, 1, 2],
        }
    if label_mode == "Binary_AD":
        return {
            "label_map": {"CN": 0, "AD": 1},
            "class_names": ["CN", "AD"],
            "class_ids": [0, 1],
        }
    if label_mode == "Binary_MCI":
        return {
            "label_map": {"CN": 0, "MCI": 1},
            "class_names": ["CN", "MCI"],
            "class_ids": [0, 1],
        }
    if label_mode == "Binary_MCI_AD":
        return {
            "label_map": {"MCI": 0, "AD": 1},
            "class_names": ["MCI", "AD"],
            "class_ids": [0, 1],
        }
    raise ValueError(f"Invalid label_mode: {label_mode}. Valid values: {VALID_LABEL_MODES}")


def move_batch_to_device(batch, device):
    """Move tensor values in a dataloader batch to the selected device."""
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def expected_calibration_error(y_true, y_prob, n_bins=15):
    """Expected Calibration Error over equal-width bins of predicted confidence.

    Confidence is the max predicted probability; a sample is "correct" when that
    argmax matches the label. Within each bin, |accuracy - mean confidence| is the
    local miscalibration, and ECE is their sample-weighted average:

        ECE = sum_m (|B_m| / n) * |acc(B_m) - conf(B_m)|

    Lower is better; 0 means confidence matches accuracy at every level. Bins with
    no samples contribute nothing.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim != 2 or len(y_true) == 0:
        return float("nan")

    confidence = y_prob.max(axis=1)
    correct = (y_prob.argmax(axis=1) == y_true).astype(float)

    # right=True so the bin edge at 1.0 is inclusive; clip keeps confidence==0 in bin 0.
    bin_ids = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        in_bin = bin_ids == b
        count = int(in_bin.sum())
        if count == 0:
            continue
        ece += (count / len(y_true)) * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def brier_score(y_true, y_prob, num_classes):
    """Multiclass Brier score: mean squared error between probabilities and one-hot.

        Brier = (1/n) * sum_i sum_k (p_ik - y_ik)^2

    Ranges from 0 (perfect) to 2 (maximally wrong). For two classes this is twice
    sklearn's binary brier_score_loss, which drops the redundant second class.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim != 2 or len(y_true) == 0:
        return float("nan")

    onehot = np.zeros_like(y_prob)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(((y_prob - onehot) ** 2).sum(axis=1).mean())


def compute_metrics(y_true, y_pred, y_prob, num_classes):
    """Compute classification metrics for diagnosis prediction.

    Shared by every trainer (train.py, train_v7.py, train_crossdataset*.py,
    train_transfer_adapt.py, XGBoost/train_xgboost.py,
    ClassicalML/train_classical.py), so the calibration metrics below are
    available for all model families without per-script changes — which is what
    lets UDD's uncertainty quality be compared against the tree/kernel baselines.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

    try:
        if num_classes == 2:
            metrics["auc"] = roc_auc_score(y_true, y_prob[:, 1])
        else:
            metrics["auc"] = roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="weighted",
            )
    except ValueError:
        metrics["auc"] = float("nan")

    metrics["ece"] = expected_calibration_error(y_true, y_prob)
    metrics["brier"] = brier_score(y_true, y_prob, num_classes)

    return metrics


def forward_model(model, batch, epoch, modality_mask):
    """Run one batch through TabularTokenUDD with the selected modality mask."""
    return model(
        pet_features=batch["pet_features"],
        clinical_features=batch["clinical_features"],
        clinical_missing_mask=batch["clinical_missing_mask"],
        mri_aseg_features=batch["mri_aseg_features"],
        y=batch["label_code"],
        global_step=epoch,
        mask=modality_mask,
    )


def train_one_epoch(
    model, loader, optimizer, device, num_classes, epoch, modality_mask,
    cvae_model=None, cvae_weight=0.1, cvae_beta=1.0, cvae_gamma=0.1,
):
    model.train()
    if cvae_model is not None:
        cvae_model.train()
    loss_meter = AverageMeter()
    cvae_loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        output = forward_model(model, batch, epoch, modality_mask)
        loss = output["loss"]

        if cvae_model is not None:
            _, cvae_losses = cvae_model(
                batch["pet_features"],
                batch["clinical_features"],
                batch["clinical_missing_mask"],
                batch["mri_aseg_features"],
                mri_in_condition=torch.rand(1).item() > 0.3,
                pet_in_condition=torch.rand(1).item() > 0.3,
            )
            cvae_loss = cvae_model.compute_loss(cvae_losses, cvae_beta, cvae_gamma)
            loss = loss + cvae_weight * cvae_loss
            cvae_loss_meter.update(cvae_loss.item(), n=batch["label_code"].size(0))

        loss.backward()
        optimizer.step()

        labels = batch["label_code"]
        probs = output["fused_probabilities"].detach()
        pred = torch.argmax(output["fused_evidence"].detach(), dim=1)

        loss_meter.update(loss.item(), n=labels.size(0))
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, np.asarray(y_prob), num_classes)
    metrics["loss"] = loss_meter.avg
    metrics["cvae_loss"] = cvae_loss_meter.avg
    return metrics


@torch.no_grad()
def evaluate(
    model, loader, device, num_classes, epoch, modality_mask,
    return_predictions=False, cvae_model=None,
):
    model.eval()
    if cvae_model is not None:
        cvae_model.eval()
    loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []
    uncertainty_values = []

    has_pet, has_clinical, has_mri = modality_mask

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        eval_mask = list(modality_mask)
        if cvae_model is not None and has_clinical and (not has_pet or not has_mri):
            recon = cvae_model.reconstruct(
                batch["clinical_features"],
                batch["clinical_missing_mask"],
                pet_features=batch["pet_features"] if has_pet else None,
                mri_features=batch["mri_aseg_features"] if has_mri else None,
            )
            batch = dict(batch)
            if not has_pet and "pet" in recon:
                batch["pet_features"] = recon["pet"]
                eval_mask[0] = True
            if not has_mri and "mri" in recon:
                batch["mri_aseg_features"] = recon["mri"]
                eval_mask[2] = True

        output = forward_model(model, batch, epoch, eval_mask)

        labels = batch["label_code"]
        probs = output["fused_probabilities"]
        pred = torch.argmax(output["fused_evidence"], dim=1)

        loss_meter.update(output["loss"].item(), n=labels.size(0))
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())
        uncertainty_values.extend(
            output["fused_uncertainty"].detach().cpu().view(-1).numpy().tolist()
        )

    metrics = compute_metrics(y_true, y_pred, np.asarray(y_prob), num_classes)
    metrics["loss"] = loss_meter.avg
    metrics["uncertainty"] = float(np.mean(uncertainty_values))

    if return_predictions:
        return metrics, np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)
    return metrics


def save_history(history, path):
    """Save per-epoch training history as CSV."""
    if not history:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_confusion_matrix(y_true, y_pred, class_names, class_ids, path):
    """Save a label-named confusion matrix as CSV."""
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\pred", *class_names])
        for label, row in zip(class_names, matrix):
            writer.writerow([label, *row.tolist()])


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_version", type=str, default="v1", choices=["v1", "v2", "v3"],
                        help="Model version to use (v1, v2, or v3).")
    parser.add_argument("--normalize", action="store_true",
                        help="Z-score normalize PET/MRI/clinical using train-set statistics.")

    # Dataset selection: "adni" (default) or "oasis"
    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl"],
                        help="Which dataset to use.")

    # Unified data directory (works for both ADNI and OASIS package directories)
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Package directory containing the clean CSV files. "
             "For ADNI: data/thesis/adni_pet_clinical_aseg_package; "
             "For OASIS: data/thesis/oasis_pet_clinical_aseg_package. "
             "When set, overrides --pet_csv/--clinical_csv/--mapping_csv for ADNI.",
    )

    # Legacy ADNI three-CSV paths (used only when --data_dir is not set)
    parser.add_argument(
        "--pet_csv",
        type=Path,
        default=(P.THESIS_ADNI_TABLES / "pet_features_clean.csv"),
    )
    parser.add_argument(
        "--clinical_csv",
        type=Path,
        default=(P.THESIS_ADNI_TABLES / "clinical_features_clean.csv"),
    )
    parser.add_argument(
        "--mapping_csv",
        type=Path,
        default=Path(
            "data/thesis/data_check_output_log/"
            "image_data_id_subject_visit_mapping_clean.csv"
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=(P.RUNS / "checkpoints_models_norm"),
    )

    parser.add_argument("--modalities", type=str, default="clinical,mri,pet")
    parser.add_argument("--label_mode", choices=VALID_LABEL_MODES, default="Multiclass")
    parser.add_argument("--n_splits", type=int, default=5,
                        help="Number of folds for K-fold CV.")
    parser.add_argument("--fold", type=int, default=-1,
                        help="Fold index (0 to n_splits-1). -1 = original single split.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # UDD architecture hyperparameters.
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num_tokens", type=int, default=16)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--attention_dropout", type=float, default=0.1)
    parser.add_argument("--lambda_epochs", type=int, default=50)

    # CVAE (Causal Autoencoder) — disabled by default for ablation.
    parser.add_argument("--use_cvae", action="store_true",
                        help="Enable CVAE for missing modality reconstruction.")
    parser.add_argument("--cvae_weight", type=float, default=0.1,
                        help="Weight of CVAE auxiliary loss in total training loss.")
    parser.add_argument("--cvae_beta", type=float, default=1.0,
                        help="KL divergence weight inside CVAE loss.")
    parser.add_argument("--cvae_gamma", type=float, default=0.1,
                        help="Decoupling regularization weight inside CVAE loss.")
    parser.add_argument("--cvae_latent_dim", type=int, default=64)
    parser.add_argument("--cvae_hidden_dim", type=int, default=256)

    return parser.parse_args()


def main():
    args = parse_args()

    model_path = str(P.model_version_dir(args.model_version))
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    TabularTokenUDD = importlib.import_module("UDD_tabular_token").TabularTokenUDD
    CausalFeatureReconstructor = importlib.import_module("CAVE").CausalFeatureReconstructor

    set_seed(args.seed)

    selected_modalities, modality_mask, modality_name, modality_file_name = parse_modalities(
        args.modalities
    )

    device = torch.device(args.device)
    label_config = get_label_config(args.label_mode)
    label_map = label_config["label_map"]
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    loader_kwargs = dict(
        label_map=label_map,
        dataset=args.dataset,
        normalize=args.normalize,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        # ADNI paths (ignored when dataset="oasis")
        pet_csv=args.pet_csv,
        clinical_csv=args.clinical_csv,
        mapping_csv=args.mapping_csv,
        # OASIS path (ignored when dataset="adni")
        data_dir=args.data_dir,
    )

    if args.fold >= 0:
        dataset, subsets, loaders, split_info = build_dataloaders_kfold(
            n_splits=args.n_splits,
            fold=args.fold,
            **loader_kwargs,
        )
    else:
        dataset, subsets, loaders, split_info = build_dataloaders(**loader_kwargs)

    sample_batch = next(iter(loaders["train"]))
    pet_dim = sample_batch["pet_features"].shape[1]
    clinical_dim = sample_batch["clinical_features"].shape[1]
    mri_dim = sample_batch["mri_aseg_features"].shape[1]

    model = TabularTokenUDD(
        classes=num_classes,
        pet_dim=pet_dim,
        clinical_dim=clinical_dim,
        mri_dim=mri_dim,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        num_tokens=args.num_tokens,
        lambda_epochs=args.lambda_epochs,
        dropout_rate=args.dropout_rate,
        attention_dropout=args.attention_dropout,
    ).to(device)

    cvae_model = None
    if args.use_cvae:
        all_pet, all_clin, all_mri = [], [], []
        for b in loaders["train"]:
            all_pet.append(b["pet_features"])
            all_clin.append(b["clinical_features"])
            all_mri.append(b["mri_aseg_features"])

        cvae_model = CausalFeatureReconstructor(
            pet_dim=pet_dim,
            clinical_dim=clinical_dim,
            mri_dim=mri_dim,
            latent_dim=args.cvae_latent_dim,
            hidden_dim=args.cvae_hidden_dim,
            dropout=args.dropout_rate,
        ).to(device)
        cvae_model.fit_standardizer(
            torch.cat(all_pet), torch.cat(all_clin), torch.cat(all_mri),
        )
        del all_pet, all_clin, all_mri

    all_params = list(model.parameters())
    if cvae_model is not None:
        all_params += list(cvae_model.parameters())

    optimizer = torch.optim.Adam(
        all_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output_dir / "best_model.pt"
    history_path = args.output_dir / "training_history.csv"
    val_confusion_path = args.output_dir / "val_confusion_matrix.csv"
    test_confusion_path = args.output_dir / "test_confusion_matrix.csv"

    best_val_acc = -1.0
    best_epoch = 0
    history = []

    print(f"Model: tabular_token_udd ({args.model_version})")
    if args.fold >= 0:
        print(f"K-Fold CV: fold {args.fold}/{args.n_splits}")
    else:
        print("Split: single 70/20/10")
    print(f"Modalities: {modality_name} | mask={modality_mask}")
    print(f"Label mode: {args.label_mode} | classes={class_names}")
    print(f"Device: {device}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Train/val/test: {len(subsets['train'])}/{len(subsets['val'])}/{len(subsets['test'])}")
    print(f"Feature dims: PET={pet_dim}, clinical={clinical_dim}, MRI={mri_dim}")
    print(
        "UDD params: "
        f"dim={args.dim}, depth={args.depth}, heads={args.heads}, "
        f"num_tokens={args.num_tokens}, dropout_rate={args.dropout_rate}, "
        f"attention_dropout={args.attention_dropout}, lambda_epochs={args.lambda_epochs}"
    )
    if cvae_model is not None:
        cvae_params = sum(p.numel() for p in cvae_model.parameters())
        print(
            f"CVAE enabled: weight={args.cvae_weight}, beta={args.cvae_beta}, "
            f"gamma={args.cvae_gamma}, latent={args.cvae_latent_dim}, "
            f"hidden={args.cvae_hidden_dim}, params={cvae_params:,}"
        )

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            num_classes,
            epoch,
            modality_mask,
            cvae_model=cvae_model,
            cvae_weight=args.cvae_weight,
            cvae_beta=args.cvae_beta,
            cvae_gamma=args.cvae_gamma,
        )
        val_metrics = evaluate(
            model,
            loaders["val"],
            device,
            num_classes,
            epoch=epoch,
            modality_mask=modality_mask,
            cvae_model=cvae_model,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_cvae_loss": train_metrics["cvae_loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_auc": train_metrics["auc"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_auc": val_metrics["auc"],
            "val_uncertainty": val_metrics["uncertainty"],
        }
        history.append(row)

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            ckpt = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "selected_modalities": selected_modalities,
                    "modality_mask": modality_mask,
                    "label_map": label_map,
                    "class_names": class_names,
                    "class_ids": class_ids,
                    "label_mode": args.label_mode,
                    "split_info": split_info,
                    "norm_stats": split_info.get("norm_stats"),
                    "pet_dim": pet_dim,
                    "clinical_dim": clinical_dim,
                    "mri_dim": mri_dim,
            }
            if cvae_model is not None:
                ckpt["cvae_state_dict"] = cvae_model.state_dict()
            torch.save(ckpt, best_model_path)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['weighted_f1']:.4f}"
        )

    save_history(history, history_path)

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if cvae_model is not None and "cvae_state_dict" in checkpoint:
        cvae_model.load_state_dict(checkpoint["cvae_state_dict"])

    val_metrics, val_true, val_pred, _ = evaluate(
        model,
        loaders["val"],
        device,
        num_classes,
        epoch=best_epoch,
        modality_mask=modality_mask,
        return_predictions=True,
        cvae_model=cvae_model,
    )
    test_metrics, test_true, test_pred, _ = evaluate(
        model,
        loaders["test"],
        device,
        num_classes,
        epoch=best_epoch,
        modality_mask=modality_mask,
        return_predictions=True,
        cvae_model=cvae_model,
    )
    save_confusion_matrix(val_true, val_pred, class_names, class_ids, val_confusion_path)
    save_confusion_matrix(test_true, test_pred, class_names, class_ids, test_confusion_path)

    print("=" * 60)
    print(f"Modalities: {modality_name}")
    print(f"Label mode: {args.label_mode}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print("Validation metrics at best checkpoint:")
    for key, value in val_metrics.items():
        print(f"  {key}: {value:.4f}")
    print("Test metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")
    print(f"Saved best model: {best_model_path}")
    print(f"Saved history: {history_path}")
    print(f"Saved val confusion matrix: {val_confusion_path}")
    print(f"Saved test confusion matrix: {test_confusion_path}")


if __name__ == "__main__":
    main()
