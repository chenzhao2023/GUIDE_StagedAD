"""Phase 1 of transfer-learning evaluation: train CrossDatasetTabularTokenUDD
(v2) jointly across a set of SOURCE datasets.

Identical training logic to train_crossdataset.py, just pointed at
/app/model/UDD/v3_crossdataset_v2 so it uses that model's transfer-learning
API (add_dataset_adapter / freeze_backbone / freeze_all_adapters_except).

The checkpoint this produces is the input to train_transfer_adapt.py (phase 2),
which extends the trained model with a new adapter for a TARGET dataset it
never saw here, freezes this phase's backbone, and fine-tunes only that new
adapter — testing whether the source datasets' diagnostic experience transfers.

Example: --datasets adni  ->  produces a checkpoint whose shared backbone was
trained purely on ADNI, ready to be adapted to OASIS or AIBL in phase 2.
"""

from pathlib import Path
import argparse
import csv
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

import importlib

sys.path.append("/app/data_loader")
sys.path.insert(0, "/app/model/UDD/v3_crossdataset_v2")

from dataloader import build_dataloaders, build_dataloaders_kfold

CrossDatasetTabularTokenUDD = importlib.import_module(
    "UDD_tabular_token"
).CrossDatasetTabularTokenUDD


VALID_MODALITIES = ("pet", "clinical", "mri")
VALID_LABEL_MODES = ("Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD")
VALID_DATASETS = ("adni", "oasis", "aibl")

DATA_DIRS = {
    "adni": Path("/app/adni_pet_clinical_aseg_package"),
    "oasis": Path("/app/oasis_pet_clinical_aseg_package"),
    "aibl": Path("/app/aibl_pet_clinical_aseg_package"),
}


class AverageMeter:
    """Track a running average such as epoch loss."""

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


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_modalities(modalities):
    selected = tuple(part.strip().lower() for part in modalities.split(",") if part.strip())
    invalid = sorted(set(selected) - set(VALID_MODALITIES))
    if invalid:
        raise ValueError(f"Invalid modalities: {invalid}. Valid values: {VALID_MODALITIES}")
    if not selected:
        raise ValueError("At least one modality must be selected.")
    mask = ["pet" in selected, "clinical" in selected, "mri" in selected]
    canonical_name = "+".join(m for m in VALID_MODALITIES if m in selected)
    return selected, mask, canonical_name


# get_label_config lives in train.py and is imported rather than copied. Four
# near-identical copies previously existed across the trainers, which is exactly
# how the calibration metrics added to compute_metrics silently missed this file.
from train import get_label_config


def move_batch_to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


# compute_metrics lives in train.py and is imported here rather than copied.
# It previously existed as four near-identical duplicates across the trainers, so
# adding the calibration metrics (ece/brier) to train.py silently left this script
# reporting the old metric set. One definition, one place to extend.
from train import compute_metrics


def forward_model(model, dataset_name, batch, epoch, modality_mask):
    return model(
        dataset_name=dataset_name,
        pet_features=batch["pet_features"],
        clinical_features=batch["clinical_features"],
        clinical_missing_mask=batch["clinical_missing_mask"],
        mri_aseg_features=batch["mri_aseg_features"],
        y=batch["label_code"],
        global_step=epoch,
        mask=modality_mask,
    )


def interleave_loaders(loaders_by_dataset):
    """Yield (dataset_name, batch), round-robin across datasets until all exhausted."""
    iterators = {name: iter(loader) for name, loader in loaders_by_dataset.items()}
    active = list(iterators.keys())
    while active:
        for name in list(active):
            try:
                yield name, next(iterators[name])
            except StopIteration:
                active.remove(name)


def train_one_epoch(model, train_loaders, optimizer, device, num_classes, epoch, modality_mask):
    model.train()
    loss_meter = AverageMeter()
    per_dataset = {name: {"y_true": [], "y_pred": [], "y_prob": []} for name in train_loaders}

    for dataset_name, batch in interleave_loaders(train_loaders):
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        output = forward_model(model, dataset_name, batch, epoch, modality_mask)
        loss = output["loss"]
        loss.backward()
        optimizer.step()

        labels = batch["label_code"]
        probs = output["fused_probabilities"].detach()
        pred = torch.argmax(output["fused_evidence"].detach(), dim=1)

        loss_meter.update(loss.item(), n=labels.size(0))
        bucket = per_dataset[dataset_name]
        bucket["y_true"].extend(labels.cpu().numpy().tolist())
        bucket["y_pred"].extend(pred.cpu().numpy().tolist())
        bucket["y_prob"].extend(probs.cpu().numpy().tolist())

    result = {"loss": loss_meter.avg, "per_dataset": {}}
    for name, bucket in per_dataset.items():
        if not bucket["y_true"]:
            continue
        result["per_dataset"][name] = compute_metrics(
            bucket["y_true"], bucket["y_pred"], np.asarray(bucket["y_prob"]), num_classes,
        )
    return result


@torch.no_grad()
def evaluate(model, dataset_name, loader, device, num_classes, epoch, modality_mask, return_predictions=False):
    model.eval()
    loss_meter = AverageMeter()
    y_true, y_pred, y_prob, uncertainties = [], [], [], []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        output = forward_model(model, dataset_name, batch, epoch, modality_mask)

        labels = batch["label_code"]
        probs = output["fused_probabilities"]
        pred = torch.argmax(output["fused_evidence"], dim=1)

        loss_meter.update(output["loss"].item(), n=labels.size(0))
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())
        uncertainties.extend(output["fused_uncertainty"].detach().cpu().view(-1).numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, np.asarray(y_prob), num_classes)
    metrics["loss"] = loss_meter.avg
    metrics["uncertainty"] = float(np.mean(uncertainties))

    if return_predictions:
        return metrics, np.asarray(y_true), np.asarray(y_pred)
    return metrics


def save_history(history, path):
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_confusion_matrix(y_true, y_pred, class_names, class_ids, path):
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *class_names])
        for label, row in zip(class_names, matrix):
            writer.writerow([label, *row.tolist()])


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated SOURCE datasets to train the shared backbone on, "
                             "e.g. 'adni' or 'adni,aibl'.")
    parser.add_argument("--modalities", type=str, default="clinical,mri,pet")
    parser.add_argument("--label_mode", choices=VALID_LABEL_MODES, default="Multiclass")
    parser.add_argument("--normalize", action="store_true")

    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=-1,
                        help="Fold index (0..n_splits-1), same fold used for every source dataset. "
                             "-1 = each dataset's original single 70/20/10 split.")

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num_tokens", type=int, default=16)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--attention_dropout", type=float, default=0.2)
    parser.add_argument("--lambda_epochs", type=int, default=50)

    parser.add_argument("--output_dir", type=Path, default=Path("/app/training_log/checkpoints_crossdataset_v2_source"))

    args = parser.parse_args()
    args.dataset_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    invalid = sorted(set(args.dataset_list) - set(VALID_DATASETS))
    if invalid:
        raise ValueError(f"Invalid datasets: {invalid}. Valid values: {VALID_DATASETS}")
    if not args.dataset_list:
        raise ValueError("--datasets must list at least one dataset.")
    return args


def build_dataset_loaders(dataset_list, label_map, args):
    """Build train/val/test loaders + split_info independently for each dataset."""
    loaders_by_dataset = {}
    split_info_by_dataset = {}
    dataset_dims = {}

    for name in dataset_list:
        loader_kwargs = dict(
            label_map=label_map,
            dataset=name,
            data_dir=DATA_DIRS[name],
            normalize=args.normalize,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        if args.fold >= 0:
            _, subsets, loaders, split_info = build_dataloaders_kfold(
                n_splits=args.n_splits, fold=args.fold, **loader_kwargs,
            )
        else:
            _, subsets, loaders, split_info = build_dataloaders(**loader_kwargs)

        loaders_by_dataset[name] = loaders
        split_info_by_dataset[name] = split_info

        sample = next(iter(loaders["train"]))
        dataset_dims[name] = {
            "pet_dim": sample["pet_features"].shape[1],
            "clinical_dim": sample["clinical_features"].shape[1],
            "mri_dim": sample["mri_aseg_features"].shape[1],
        }
        print(
            f"  [{name}] pet={dataset_dims[name]['pet_dim']} "
            f"clinical={dataset_dims[name]['clinical_dim']} "
            f"mri={dataset_dims[name]['mri_dim']} | "
            f"train/val/test = {len(subsets['train'])}/{len(subsets['val'])}/{len(subsets['test'])}"
        )

    return loaders_by_dataset, split_info_by_dataset, dataset_dims


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    selected_modalities, modality_mask, modality_name = parse_modalities(args.modalities)
    label_config = get_label_config(args.label_mode)
    label_map = label_config["label_map"]
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    print(f"[Phase 1 — source training] Datasets: {args.dataset_list}")
    print(f"Label mode: {args.label_mode} | classes={class_names}")
    print(f"Modalities: {modality_name} | mask={modality_mask}")
    print("Building per-dataset loaders...")
    loaders_by_dataset, split_info_by_dataset, dataset_dims = build_dataset_loaders(
        args.dataset_list, label_map, args,
    )

    model = CrossDatasetTabularTokenUDD(
        classes=num_classes,
        dataset_dims=dataset_dims,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        num_tokens=args.num_tokens,
        lambda_epochs=args.lambda_epochs,
        dropout_rate=args.dropout_rate,
        attention_dropout=args.attention_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    shared_params = sum(
        p.numel() for n, p in model.named_parameters()
        if not (n.startswith("pet_tokenizers") or n.startswith("clinical_tokenizers") or n.startswith("mri_tokenizers"))
    )
    print(f"Total params: {total_params:,} | shared backbone params: {shared_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output_dir / "best_model.pt"
    history_path = args.output_dir / "training_history.csv"

    best_avg_val_acc = -1.0
    best_epoch = 0
    history = []

    train_loaders = {name: loaders_by_dataset[name]["train"] for name in args.dataset_list}

    for epoch in range(1, args.epochs + 1):
        train_result = train_one_epoch(model, train_loaders, optimizer, device, num_classes, epoch, modality_mask)

        val_metrics_by_dataset = {}
        for name in args.dataset_list:
            val_metrics_by_dataset[name] = evaluate(
                model, name, loaders_by_dataset[name]["val"], device, num_classes, epoch, modality_mask,
            )
        avg_val_acc = float(np.mean([m["accuracy"] for m in val_metrics_by_dataset.values()]))

        row = {"epoch": epoch, "train_loss": train_result["loss"], "avg_val_accuracy": avg_val_acc}
        for name in args.dataset_list:
            row[f"train_{name}_accuracy"] = train_result["per_dataset"].get(name, {}).get("accuracy", float("nan"))
            row[f"val_{name}_accuracy"] = val_metrics_by_dataset[name]["accuracy"]
            row[f"val_{name}_weighted_f1"] = val_metrics_by_dataset[name]["weighted_f1"]
            row[f"val_{name}_auc"] = val_metrics_by_dataset[name]["auc"]
            row[f"val_{name}_uncertainty"] = val_metrics_by_dataset[name]["uncertainty"]
        history.append(row)

        if avg_val_acc > best_avg_val_acc:
            best_avg_val_acc = avg_val_acc
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
                "dataset_dims": dataset_dims,
                "label_map": label_map,
                "class_names": class_names,
                "class_ids": class_ids,
                "label_mode": args.label_mode,
                "modality_mask": modality_mask,
                "split_info_by_dataset": split_info_by_dataset,
            }, best_model_path)

        if epoch <= 3 or epoch % 10 == 0:
            per_ds = " | ".join(f"{name}_val={val_metrics_by_dataset[name]['accuracy']:.4f}" for name in args.dataset_list)
            print(f"Epoch {epoch:03d} | train_loss={train_result['loss']:.4f} | avg_val_acc={avg_val_acc:.4f} | {per_ds}")

    save_history(history, history_path)

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    print("=" * 60)
    print(f"Best epoch: {best_epoch} | avg val accuracy: {best_avg_val_acc:.4f}")
    for name in args.dataset_list:
        test_metrics, test_true, test_pred = evaluate(
            model, name, loaders_by_dataset[name]["test"], device, num_classes,
            epoch=best_epoch, modality_mask=modality_mask, return_predictions=True,
        )
        test_cm_path = args.output_dir / f"test_confusion_matrix_{name}.csv"
        save_confusion_matrix(test_true, test_pred, class_names, class_ids, test_cm_path)
        print(f"[{name}] test_accuracy={test_metrics['accuracy']:.4f} | test_f1={test_metrics['weighted_f1']:.4f} | test_auc={test_metrics['auc']:.4f}")
        print(f"  Saved: {test_cm_path}")

    print(f"Saved best model: {best_model_path}")
    print(f"Saved history: {history_path}")
    print(f"\nPhase 1 done. Use this checkpoint with train_transfer_adapt.py --checkpoint {best_model_path} "
          f"--target_dataset <held-out dataset> to test transfer.")


if __name__ == "__main__":
    main()
