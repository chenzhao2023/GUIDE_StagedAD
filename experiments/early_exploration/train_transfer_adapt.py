"""Phase 2 of transfer-learning evaluation: adapt a source-trained
CrossDatasetTabularTokenUDD (v2) checkpoint to a TARGET dataset it never saw
during phase-1 (source) training.

Loads a checkpoint from train_crossdataset_v2.py, attaches a brand-new input
adapter (add_dataset_adapter) for --target_dataset, freezes everything else
(freeze_backbone + freeze_all_adapters_except), and trains ONLY that new
adapter on the target dataset's own train split. The shared backbone's weights
— learned purely from the source dataset(s) — never change here.

Reports three numbers so you can read the transfer story directly:
  1. "random adapter" val/test accuracy — the new adapter before any training
     at all (near-chance; a sanity floor, not a real baseline).
  2. "adapter-only" val/test accuracy — after fine-tuning just the new adapter
     with the source backbone frozen. This is the actual transfer result:
     does the source dataset's shared backbone give the target dataset a
     usable diagnostic representation for free?
  3. Compare (2) against the target dataset's own from-scratch single-dataset
     result (e.g. from run_crossdataset_grid.sh's solo run for that dataset) —
     this script does NOT fetch that automatically; look it up yourself and
     compare, since it may come from a different training run entirely.

Example:
    python train_crossdataset_v2.py --datasets adni --label_mode Binary_AD --fold 0 \\
        --output_dir /app/training_log/checkpoints_transfer_source/adni_only

    python train_transfer_adapt.py \\
        --checkpoint /app/training_log/checkpoints_transfer_source/adni_only/best_model.pt \\
        --target_dataset oasis --fold 0 \\
        --output_dir /app/training_log/checkpoints_transfer_target/adni_to_oasis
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


VALID_DATASETS = ("adni", "oasis", "aibl")
DATA_DIRS = {
    "adni": Path("/app/adni_pet_clinical_aseg_package"),
    "oasis": Path("/app/oasis_pet_clinical_aseg_package"),
    "aibl": Path("/app/aibl_pet_clinical_aseg_package"),
}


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


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def train_one_epoch(model, loader, optimizer, device, num_classes, epoch, modality_mask, dataset_name):
    model.train()
    loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []

    for batch in loader:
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
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, np.asarray(y_prob), num_classes)
    metrics["loss"] = loss_meter.avg
    return metrics


@torch.no_grad()
def evaluate(model, dataset_name, loader, device, num_classes, epoch, modality_mask, return_predictions=False):
    model.eval()
    loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []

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

    metrics = compute_metrics(y_true, y_pred, np.asarray(y_prob), num_classes)
    metrics["loss"] = loss_meter.avg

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

    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="best_model.pt produced by train_crossdataset_v2.py (phase 1).")
    parser.add_argument("--target_dataset", choices=VALID_DATASETS, required=True,
                        help="Dataset the source model never saw during phase-1 training.")

    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0,
                        help="Fold index for the TARGET dataset's own k-fold split "
                             "(independent of whatever fold phase 1 used for the source).")

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4,
                        help="Adapter-only fine-tuning typically wants a higher LR than full "
                             "joint training since far fewer parameters are being updated.")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--output_dir", type=Path, required=True)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    print(f"Loading phase-1 checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    source_args = ckpt["args"]
    source_datasets = source_args["dataset_list"]
    label_map = ckpt["label_map"]
    class_names = ckpt["class_names"]
    class_ids = ckpt["class_ids"]
    num_classes = len(class_ids)
    modality_mask = ckpt["modality_mask"]

    if args.target_dataset in source_datasets:
        raise ValueError(
            f"--target_dataset={args.target_dataset!r} was already part of phase-1 source "
            f"training ({source_datasets}) — this script is for datasets NOT seen in phase 1."
        )

    print(f"Source datasets (phase 1, backbone will be frozen): {source_datasets}")
    print(f"Target dataset (new adapter, fine-tuned):            {args.target_dataset}")
    print(f"Label mode: {source_args['label_mode']} | classes={class_names}")

    # Rebuild the phase-1 model exactly, then load its trained weights.
    model = CrossDatasetTabularTokenUDD(
        classes=num_classes,
        dataset_dims=ckpt["dataset_dims"],
        dim=source_args["dim"],
        depth=source_args["depth"],
        heads=source_args["heads"],
        num_tokens=source_args["num_tokens"],
        lambda_epochs=source_args["lambda_epochs"],
        dropout_rate=source_args["dropout_rate"],
        attention_dropout=source_args["attention_dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Build the target dataset's loaders, using the SAME label task as phase 1.
    loader_kwargs = dict(
        label_map=label_map,
        dataset=args.target_dataset,
        data_dir=DATA_DIRS[args.target_dataset],
        normalize=source_args["normalize"],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    _, subsets, loaders, split_info = build_dataloaders_kfold(
        n_splits=args.n_splits, fold=args.fold, **loader_kwargs,
    )
    sample = next(iter(loaders["train"]))
    target_dims = {
        "pet_dim": sample["pet_features"].shape[1],
        "clinical_dim": sample["clinical_features"].shape[1],
        "mri_dim": sample["mri_aseg_features"].shape[1],
    }
    print(
        f"[{args.target_dataset}] pet={target_dims['pet_dim']} clinical={target_dims['clinical_dim']} "
        f"mri={target_dims['mri_dim']} | train/val/test = "
        f"{len(subsets['train'])}/{len(subsets['val'])}/{len(subsets['test'])}"
    )

    # Attach a brand-new adapter for the target dataset, then freeze everything else.
    model.add_dataset_adapter(args.target_dataset, **target_dims)
    model.freeze_backbone()
    model.freeze_all_adapters_except(args.target_dataset)

    n_trainable = sum(p.numel() for p in model.trainable_parameters())
    n_frozen = sum(p.numel() for p in model.parameters()) - n_trainable
    print(f"Trainable (new adapter only): {n_trainable:,} | Frozen (backbone + source adapters): {n_frozen:,}")

    # ── 1. Random-adapter sanity floor, before any target-side training ────
    random_val = evaluate(model, args.target_dataset, loaders["val"], device, num_classes, epoch=0, modality_mask=modality_mask)
    random_test = evaluate(model, args.target_dataset, loaders["test"], device, num_classes, epoch=0, modality_mask=modality_mask)
    print(f"\n[Random adapter, no fine-tuning] val_acc={random_val['accuracy']:.4f}  test_acc={random_test['accuracy']:.4f}")
    print("  (near-chance is expected here — this is a floor, not a real result)")

    # ── 2. Adapter-only fine-tuning, backbone frozen ────────────────────────
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output_dir / "best_model.pt"
    history_path = args.output_dir / "training_history.csv"

    best_val_acc = -1.0
    best_epoch = 0
    history = []

    print(f"\nFine-tuning adapter for {args.epochs} epochs (backbone frozen)...")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model, loaders["train"], optimizer, device, num_classes, epoch, modality_mask, args.target_dataset,
        )
        val_metrics = evaluate(model, args.target_dataset, loaders["val"], device, num_classes, epoch, modality_mask)

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"], "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"], "val_accuracy": val_metrics["accuracy"],
            "val_weighted_f1": val_metrics["weighted_f1"], "val_auc": val_metrics["auc"],
        })

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "source_datasets": source_datasets,
                "target_dataset": args.target_dataset,
                "target_dims": target_dims,
                "label_map": label_map,
                "class_names": class_names,
                "class_ids": class_ids,
                "modality_mask": modality_mask,
                "split_info": split_info,
                "random_adapter_val": random_val,
                "random_adapter_test": random_test,
            }, best_model_path)

        if epoch <= 3 or epoch % 20 == 0:
            print(f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.4f} | train_acc={train_metrics['accuracy']:.4f} "
                  f"| val_acc={val_metrics['accuracy']:.4f}")

    save_history(history, history_path)

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, test_true, test_pred = evaluate(
        model, args.target_dataset, loaders["test"], device, num_classes,
        epoch=best_epoch, modality_mask=modality_mask, return_predictions=True,
    )
    save_confusion_matrix(test_true, test_pred, class_names, class_ids, args.output_dir / "test_confusion_matrix.csv")

    print("\n" + "=" * 60)
    print(f"Source -> Target: {source_datasets} -> {args.target_dataset}")
    print(f"Best epoch: {best_epoch}")
    print(f"[Random adapter]        val_acc={random_val['accuracy']:.4f}  test_acc={random_test['accuracy']:.4f}")
    print(f"[Adapter-only fine-tune] val_acc={best_val_acc:.4f}  test_acc={test_metrics['accuracy']:.4f}  "
          f"test_f1={test_metrics['weighted_f1']:.4f}  test_auc={test_metrics['auc']:.4f}")
    print(f"\nCompare test_acc={test_metrics['accuracy']:.4f} against {args.target_dataset}'s own from-scratch "
          f"single-dataset baseline (e.g. from run_crossdataset_grid.sh) to see whether the "
          f"{source_datasets} backbone's experience actually helped.")
    print(f"\nSaved best model: {best_model_path}")
    print(f"Saved history: {history_path}")


if __name__ == "__main__":
    main()
