"""Train the v7 tabular-token UDD model with genuinely joint CVAE+classifier training.

This is a dedicated variant of train.py for model/guide. It exists because
the proposal (Section 4.7) claims the Causal CVAE is "trained through an
end-to-end joint optimization strategy with the primary diagnostic model,
ensuring that the generated features are directly discriminative for the
classification task." train.py's --use_cvae path does NOT achieve this: it
just sums the CVAE's own reconstruction loss with the classifier's loss before
a single backward() — the classifier always trains on real features, so no
classification-loss gradient ever reaches the CVAE's parameters.

train_v7.py adds --cvae_joint_training: each batch, one modality is randomly
simulated as missing and replaced by a CVAE reconstruction drawn from the prior
only (no ground-truth peek — the same path used at real inference time via
CAVE.reconstruct(), just without @torch.no_grad()). The classifier is fed that
reconstructed feature, so the classification loss gradient genuinely flows back
through the CVAE's prior encoder and decoder. See
CausalFeatureReconstructor.reconstruct_differentiable() in v7/CAVE.py.

SVMAuditor training is intentionally NOT part of this script — it is fit via
train_svm_auditor.py against an already-trained (frozen) checkpoint produced
here, since it's a self-supervised sklearn model, not a differentiable layer
that participates in this joint backward pass.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

import importlib

sys.path.append(str(P.DATA_LOADER))

from dataloader import build_dataloaders, build_dataloaders_kfold

# The model classes are resolved in main() from --model_version rather than at import time,
# because every version directory holds a module named UDD_tabular_token and only sys.path
# order decides which one wins. train.py:434 already does it this way; v7 used to hardcode
# the path here, which made it impossible to reach v8 without editing the file.
TabularTokenUDD = None
CausalFeatureReconstructor = None


def _load_model_classes(model_version):
    """Put model/guide (v7) or history/guide_model_versions/<version> first on sys.path and import the classes from it."""
    global TabularTokenUDD, CausalFeatureReconstructor
    model_path = str(P.model_version_dir(model_version))
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    TabularTokenUDD = importlib.import_module("UDD_tabular_token").TabularTokenUDD
    CausalFeatureReconstructor = importlib.import_module("CAVE").CausalFeatureReconstructor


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


# get_label_config lives in train.py and is imported rather than copied. Four
# near-identical copies previously existed across the trainers, which is exactly
# how the calibration metrics added to compute_metrics silently missed this file.
from train import get_label_config


def move_batch_to_device(batch, device):
    """Move tensor values in a dataloader batch to the selected device."""
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


# compute_metrics lives in train.py and is imported here rather than copied.
# It previously existed as four near-identical duplicates across the trainers, so
# adding the calibration metrics (ece/brier) to train.py silently left this script
# reporting the old metric set. One definition, one place to extend.
from train import compute_metrics


def load_kd_teacher(kd_probs_dir):
    """Load an offline distillation teacher: out-of-fold soft labels for the TRAIN
    split, keyed by image_data_id. Produced outside this script (e.g. by a TabPFN
    teacher, in an isolated venv with newer sklearn than requirements.txt pins) --
    see ids_train.npy / teacher_train_probs.npy. Returns {image_data_id: FloatTensor}.
    """
    ids = np.load(kd_probs_dir / "ids_train.npy")
    probs = np.load(kd_probs_dir / "teacher_train_probs.npy")
    return {
        str(iid): torch.tensor(p, dtype=torch.float32) for iid, p in zip(ids.tolist(), probs)
    }


def kd_loss_term(teacher_lookup, batch, output, device, per_view=False, modality_mask=None):
    """KL(student probabilities || teacher soft label), batch-mean.

    Originally applied only to the fused (post-DS_Combin) probabilities -- which turned out
    to be a real limitation: the teacher's signal never reached the per-modality evidence
    heads (PET/clinical/MRI), only the fusion output, even though EDL's own loss trains each
    active view separately precisely because fusion quality depends on each view being
    individually informative. per_view=True adds the same teacher target as a KD loss on
    each active view's own alpha-derived probabilities too, so the signal reaches the
    per-modality heads instead of stopping at the last step.
    """
    teacher_probs = torch.stack(
        [teacher_lookup[str(iid)] for iid in batch["image_data_id"]]
    ).to(device)

    def kl(probs):
        return F.kl_div(torch.log(probs.clamp_min(1e-8)), teacher_probs, reduction="batchmean")

    loss = kl(output["fused_probabilities"])
    if per_view:
        for view_idx, is_active in enumerate(modality_mask):
            if is_active:
                alpha = output["evidence"][view_idx] + 1
                view_probs = alpha / alpha.sum(dim=1, keepdim=True)
                loss = loss + kl(view_probs)
    return loss


def load_tabpfn_embed_lookup(embed_dir):
    """Load precomputed TabPFN embeddings for train+val+test (all extracted for the same
    fold -- see scratchpad/extract_tabpfn_embeddings.py) into one {image_data_id: FloatTensor}
    dict. One combined lookup rather than per-split ones since forward_model doesn't know
    which split a batch came from, only image_data_id.
    """
    lookup = {}
    for split in ("train", "val", "test"):
        ids = np.load(embed_dir / f"ids_{split}.npy")
        embeds = np.load(embed_dir / f"tabpfn_embed_{split}.npy")
        for iid, e in zip(ids.tolist(), embeds):
            lookup[str(iid)] = torch.tensor(e, dtype=torch.float32)
    return lookup


def forward_model(
    model, batch, epoch, modality_mask, device=None,
    retrieval_candidates=None, use_in_batch_retrieval=False,
    tabpfn_embed_lookup=None,
):
    """Run one batch through TabularTokenUDD with the selected modality mask.

    retrieval_candidates / use_in_batch_retrieval: v11 (RetrievalView) only. tabpfn_embed_lookup:
    v12 (frozen TabPFN-embedding view) only, requires device. Ignored by v7-v11's
    TabularTokenUDD.forward(), which has no such parameters -- but every version's __main__
    smoke test and every existing caller here passes none of them, so passing them only when
    non-default keeps those calls byte-identical to before.
    """
    kwargs = {}
    if retrieval_candidates is not None:
        kwargs["retrieval_candidates"] = retrieval_candidates
    if use_in_batch_retrieval:
        kwargs["use_in_batch_retrieval"] = use_in_batch_retrieval
    if tabpfn_embed_lookup is not None:
        kwargs["tabpfn_embed"] = torch.stack(
            [tabpfn_embed_lookup[str(iid)] for iid in batch["image_data_id"]]
        ).to(device)
    return model(
        pet_features=batch["pet_features"],
        clinical_features=batch["clinical_features"],
        clinical_missing_mask=batch["clinical_missing_mask"],
        mri_aseg_features=batch["mri_aseg_features"],
        y=batch["label_code"],
        global_step=epoch,
        mask=modality_mask,
        **kwargs,
    )


@torch.no_grad()
def encode_retrieval_pool(model, loader, device, modality_mask):
    """Encode a dataset (typically the training set) into (sample_embed, label) pairs for
    RetrievalView's eval-time candidate pool. Must be re-run whenever model weights have
    changed since the last call -- i.e. every epoch, since infer() depends on current
    weights and eval() mode (called by the checkpoint-reload evaluate() below) turns
    dropout off, making this deterministic given the weights but not identical to a
    training-mode encoding of the same rows.
    """
    model.eval()
    embeds, labels = [], []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        evidence = model.infer(
            pet_features=batch["pet_features"],
            clinical_features=batch["clinical_features"],
            clinical_missing_mask=batch["clinical_missing_mask"],
            mri_aseg_features=batch["mri_aseg_features"],
            mask=modality_mask,
        )
        embeds.append(evidence["sample_embed"])
        labels.append(batch["label_code"].to(device))
    return torch.cat(embeds, dim=0), torch.cat(labels, dim=0)


def train_one_epoch(
    model, loader, optimizer, device, num_classes, epoch, modality_mask,
    cvae_model=None, cvae_weight=0.1, cvae_beta=1.0, cvae_gamma=0.1,
    kd_teacher=None, kd_weight=0.0, kd_per_view=False, use_retrieval=False,
    tabpfn_embed_lookup=None,
):
    """Baseline epoch loop (no CVAE, or the old weak-joint CVAE: losses summed,
    but the classifier never actually sees CVAE-reconstructed features). Kept
    for ablation comparisons against --cvae_joint_training.
    """
    model.train()
    if cvae_model is not None:
        cvae_model.train()
    loss_meter = AverageMeter()
    cvae_loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        output = forward_model(
            model, batch, epoch, modality_mask, device=device,
            use_in_batch_retrieval=use_retrieval, tabpfn_embed_lookup=tabpfn_embed_lookup,
        )
        loss = output["loss"]

        if kd_teacher is not None and kd_weight > 0:
            loss = loss + kd_weight * kd_loss_term(
                kd_teacher, batch, output, device,
                per_view=kd_per_view, modality_mask=modality_mask,
            )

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


def train_one_epoch_cvae_joint(
    model, loader, optimizer, device, num_classes, epoch, modality_mask,
    cvae_model, cvae_weight=0.1, cvae_beta=1.0, cvae_gamma=0.1,
    drop_pet_prob=0.3, drop_mri_prob=0.3,
    kd_teacher=None, kd_weight=0.0, kd_per_view=False, use_retrieval=False,
    tabpfn_embed_lookup=None,
):
    """Real gradient-linked joint training of the CVAE and the classifier.

    Each batch does two things with the CVAE:
      1. Standard VAE training — cvae_model(...) sees the true target and
         trains via its own recon/KL/decouple loss (needed regardless, this is
         how the CVAE learns to reconstruct at all).
      2. Independently, one modality is randomly simulated as missing for this
         batch. A replacement is drawn via reconstruct_differentiable(), which
         uses ONLY the prior (never sees the true target — no leakage), but
         keeps gradients enabled. The classifier is fed THIS reconstructed
         feature (not the ground truth) for the simulated-missing modality, so
         the classification loss backprops through the CVAE's prior encoder
         and decoder. That is what makes the generated features "directly
         discriminative for the classification task" per the proposal, rather
         than merely accurate reconstructions.
    """
    model.train()
    cvae_model.train()
    loss_meter = AverageMeter()
    cvae_loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []

    has_pet, has_clinical, has_mri = modality_mask

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        pet = batch["pet_features"]
        clin = batch["clinical_features"]
        cmask = batch["clinical_missing_mask"]
        mri = batch["mri_aseg_features"]

        # (1) CVAE's own reconstruction training (sees the real target).
        _, cvae_losses = cvae_model(
            pet, clin, cmask, mri,
            mri_in_condition=torch.rand(1).item() > drop_mri_prob,
            pet_in_condition=torch.rand(1).item() > drop_pet_prob,
        )
        cvae_loss = cvae_model.compute_loss(cvae_losses, cvae_beta, cvae_gamma)

        # (2) Simulate one modality missing, substitute a gradient-carrying
        #     prior reconstruction, and feed THAT to the classifier.
        r = torch.rand(1).item()
        pet_in, mri_in = pet, mri
        # MRI's threshold is offset by drop_pet_prob only when PET is actually in play
        # (has_pet=True): that offset is what makes r's range for MRI [drop_pet_prob,
        # drop_pet_prob+drop_mri_prob) exactly drop_mri_prob wide when PET may have
        # already consumed the [0, drop_pet_prob) range above. Carrying that offset
        # when has_pet=False (PET excluded from --modalities, so the `if` above never
        # fires) would silently double MRI's drop rate to drop_pet_prob+drop_mri_prob.
        mri_threshold = drop_pet_prob + drop_mri_prob if has_pet else drop_mri_prob
        if has_pet and r < drop_pet_prob:
            recon = cvae_model.reconstruct_differentiable(
                clin, cmask, pet_features=None, mri_features=mri,
            )
            pet_in = recon["pet"]
        elif has_mri and r < mri_threshold:
            recon = cvae_model.reconstruct_differentiable(
                clin, cmask, pet_features=pet, mri_features=None,
            )
            mri_in = recon["mri"]

        extra_kwargs = {"use_in_batch_retrieval": True} if use_retrieval else {}
        if tabpfn_embed_lookup is not None:
            extra_kwargs["tabpfn_embed"] = torch.stack(
                [tabpfn_embed_lookup[str(iid)] for iid in batch["image_data_id"]]
            ).to(device)
        output = model(
            pet_features=pet_in,
            clinical_features=clin,
            clinical_missing_mask=cmask,
            mri_aseg_features=mri_in,
            y=batch["label_code"],
            global_step=epoch,
            mask=modality_mask,
            **extra_kwargs,
        )
        cls_loss = output["loss"]

        loss = cls_loss + cvae_weight * cvae_loss
        if kd_teacher is not None and kd_weight > 0:
            loss = loss + kd_weight * kd_loss_term(
                kd_teacher, batch, output, device,
                per_view=kd_per_view, modality_mask=modality_mask,
            )
        loss.backward()
        optimizer.step()

        labels = batch["label_code"]
        probs = output["fused_probabilities"].detach()
        pred = torch.argmax(output["fused_evidence"].detach(), dim=1)

        loss_meter.update(loss.item(), n=labels.size(0))
        cvae_loss_meter.update(cvae_loss.item(), n=labels.size(0))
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
    train_loader=None, use_retrieval=False,
    tabpfn_embed_lookup=None,
):
    """Unchanged from train.py — inference-time CVAE reconstruction already uses
    the correct no_grad, prior-only path (reconstruct() -> generate()), so it
    doesn't need a joint-training-specific variant.

    use_retrieval requires train_loader: RetrievalView's eval-time candidates are the
    TRAINING set (never val/test rows, so no leakage), re-encoded once per call with
    current weights via encode_retrieval_pool -- one extra no_grad pass over train_loader
    before scoring loader's batches. Encoded under the plain `modality_mask` regardless of
    any per-batch CVAE reconstruction applied to the scored batches below (eval_mask) --
    a known simplification: the candidate pool doesn't get the same reconstructed-modality
    treatment as anchors. Harmless for the full-modality runs this was built for, where
    eval_mask never diverges from modality_mask.
    """
    model.eval()
    if cvae_model is not None:
        cvae_model.eval()
    loss_meter = AverageMeter()
    y_true, y_pred, y_prob = [], [], []
    uncertainty_values = []

    has_pet, has_clinical, has_mri = modality_mask

    retrieval_pool = None
    if use_retrieval:
        if train_loader is None:
            raise ValueError("evaluate(use_retrieval=True) requires train_loader.")
        retrieval_pool = encode_retrieval_pool(model, train_loader, device, modality_mask)
        model.eval()  # encode_retrieval_pool leaves the model in eval(); explicit for clarity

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

        output = forward_model(
            model, batch, epoch, eval_mask, device=device,
            retrieval_candidates=retrieval_pool, tabpfn_embed_lookup=tabpfn_embed_lookup,
        )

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


def save_predictions(y_true, y_pred, y_prob, class_names, path):
    """Save per-sample labels, predictions, and class probabilities as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["y_true", "y_pred", *[f"p_{name}" for name in class_names]])
        for true_label, pred_label, probs in zip(y_true, y_pred, y_prob):
            writer.writerow([int(true_label), int(pred_label), *[float(p) for p in probs]])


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
        writer.writerow(["true\\pred", *class_names])
        for label, row in zip(class_names, matrix):
            writer.writerow([label, *row.tolist()])


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--normalize", action="store_true",
                        help="Z-score normalize PET/MRI/clinical using train-set statistics.")

    parser.add_argument("--dataset", type=str, default="adni", choices=["adni", "oasis", "aibl", "table"],
                        help="Which dataset to use.")

    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Package directory containing the clean CSV files. "
             "For ADNI: data/thesis/adni_pet_clinical_aseg_package; "
             "For OASIS: data/thesis/oasis_pet_clinical_aseg_package. "
             "When set, overrides --pet_csv/--clinical_csv/--mapping_csv for ADNI.",
    )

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
        default=(P.RUNS / "checkpoints_v7"),
    )

    parser.add_argument("--modalities", type=str, default="clinical,mri,pet")
    parser.add_argument("--label_mode", choices=VALID_LABEL_MODES, default="Multiclass")
    parser.add_argument("--n_splits", type=int, default=5,
                        help="Number of folds for K-fold CV.")
    parser.add_argument("--fold", type=int, default=-1,
                        help="Fold index (0 to n_splits-1). -1 = original single split.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--pca_variance", type=float, default=None,
        help="Replace PET and MRI features with the principal components explaining this "
             "fraction of their variance, e.g. 0.95. Fitted on the training split only. "
             "Clinical features are left untouched. Off by default.")
    parser.add_argument("--save_optimizer_state", action="store_true",
        help="Also store optimizer_state_dict in the checkpoint. Roughly triples the "
             "file size (Adam keeps two moments per parameter) and is only needed to "
             "resume an interrupted run — no analysis code reads it.")
    parser.add_argument("--discard_checkpoint", action="store_true",
        help="Delete best_model.pt once the final val/test evaluation has been written. "
             "For large sweeps where only results.json and the prediction CSVs are ever "
             "consumed, this keeps the study's disk footprint proportional to metrics "
             "rather than to weights.")
    parser.add_argument("--model_version", type=str, default="v7",
                        choices=["v7", "v8", "v9", "v10", "v11", "v12", "v13"],
                        help="Which model/guide (v7) or history/guide_model_versions/<version> to import the model from. v8 "
                             "replaces the dense per-modality tokenizer with an "
                             "FT-Transformer per-feature one, so that attention inside a "
                             "modality relates features to each other; everything "
                             "downstream (cross-modal attention, DS fusion, EDL loss, CAVE) "
                             "is identical. v9 is architecturally v8's FT tokenizer verbatim "
                             "(the armB/armC screen in checkpoints_v8_ft_screen showed it "
                             "winning val accuracy on all 3 datasets) -- v9's actual changes "
                             "are training-recipe ones: --kd_weight/--kd_probs_dir "
                             "distillation and (run externally) multi-seed ensembling, "
                             "aimed at the run-to-run noise (0.094) the hyperparameter LHS "
                             "study found dwarfs any single hyperparameter's effect (0.045). "
                             "v10 adds --pool_tokens (AttentionPool restoring token-count "
                             "parity across modalities before Global_Attention). v11 adds "
                             "--use_retrieval (RetrievalView, TabR-style: a fourth "
                             "evidential view built from attending over OTHER labeled "
                             "samples, not just this one) -- tried and retired, no accuracy "
                             "gain and worse calibration. v12 adds --use_tabpfn_embed "
                             "instead: a fourth evidential view from a FROZEN, offline- "
                             "precomputed TabPFN embedding, reusing TabPFN's own "
                             "meta-learned prior rather than re-deriving cross-sample "
                             "reasoning from scratch the way v11 tried to. Default v7 keeps "
                             "existing behaviour.")
    parser.add_argument("--feature_budget", type=int, default=None,
                        help="Keep only this many PET and MRI columns, chosen on the "
                             "training rows. Needed by v8: one token per feature means "
                             "attention cost grows with the square of the feature count, "
                             "and AIBL's MRI block alone is 12320 columns. A modality with "
                             "fewer columns than the budget is left untouched.")
    parser.add_argument("--feature_select", type=str, default="f_classif",
                        choices=["f_classif", "mutual_info"],
                        help="Scoring function behind --feature_budget.")
    parser.add_argument("--tokenizer", type=str, default="ft", choices=["ft", "dense"],
                        help="v8+ only. 'ft' gives every feature its own token; 'dense' is "
                             "v7's single reshaped projection, kept so the two can be "
                             "compared without also changing the model version.")
    parser.add_argument("--pool_tokens", type=int, default=0,
                        help="v10 only, requires --tokenizer ft. Pools each modality's "
                             "per-feature tokens down to this many summary tokens (via "
                             "AttentionPool) before Global_Attention, so PET/MRI's few "
                             "hundred FT tokens stop outnumbering clinical's 37 in the "
                             "shared cross-modal key/value context. 0 (default) disables "
                             "pooling and reproduces v9 exactly.")
    parser.add_argument("--use_retrieval", action="store_true",
                        help="v11 only. Adds RetrievalView as a fourth evidential view: "
                             "TabR-style attention over OTHER labeled samples (in-batch "
                             "during training, the full training set re-encoded once per "
                             "evaluate() call for val/test), joining PET/clinical/MRI in "
                             "the same DS_Combin fusion. Off by default (reproduces v10).")
    parser.add_argument("--use_tabpfn_embed", action="store_true",
                        help="v12 only. Adds a fourth evidential view built from a frozen, "
                             "offline-precomputed TabPFN embedding (see "
                             "scratchpad/extract_tabpfn_embeddings.py), requires "
                             "--tabpfn_embed_dir. Off by default (reproduces v10).")
    parser.add_argument("--tabpfn_embed_dir", type=Path, default=None,
                        help="Directory with ids_{train,val,test}.npy and "
                             "tabpfn_embed_{train,val,test}.npy for this fold. Required if "
                             "--use_tabpfn_embed. Embeddings are computed from the FULL "
                             "pet+clinical+mri concatenation, so this view is only meaningful "
                             "when --modalities includes all three.")
    parser.add_argument("--refit_on_train_val", action="store_true",
                        help="Final-model protocol: train on train+val instead of train "
                             "alone. Validation has already been spent choosing the epoch in "
                             "an earlier pass, so holding those subjects out a second time "
                             "buys nothing — for ADNI it leaves 107 of 540 available training "
                             "subjects unused. Requires --epochs to be the epoch that earlier "
                             "pass selected; early stopping and checkpoint selection are "
                             "switched off, because val is now part of training and its "
                             "metrics no longer measure generalisation.")
    parser.add_argument("--selection_metric", type=str, default="accuracy",
                        choices=["accuracy", "loss", "macro_f1", "weighted_f1", "auc",
                                 "smoothed_accuracy"],
                        help="Validation metric the checkpoint is selected on. UDD drops "
                             "0.053 from validation to test where XGBoost drops 0.0016, and "
                             "argmax over a noisy 79-281 sample validation fold is one "
                             "candidate cause: the maximum of a noisy curve is biased high.")
    parser.add_argument("--selection_smooth_k", type=int, default=5,
                        help="Window for --selection_metric smoothed_accuracy. A moving "
                             "average is less easily fooled by a single lucky epoch.")
    parser.add_argument("--log_test_curve", action="store_true",
                        help="Also evaluate the TEST split every epoch and log it into "
                             "training_history.csv. This exists so selection rules can be "
                             "compared retrospectively from one training pass. The test "
                             "curve is NEVER read by the selection or early-stopping logic "
                             "below — grep for 'test_curve' to verify. Off by default.")
    parser.add_argument("--class_weighted", action="store_true",
                        help="Weight the evidential loss by inverse class frequency of the "
                             "training split (w_c = N / (K * n_c)). Off by default.")
    parser.add_argument("--early_stop_patience", type=int, default=-1,
        help="Stop once val_accuracy has not improved for this many consecutive "
             "epochs. -1 (default) disables it, preserving the original "
             "train-all-epochs behaviour of existing runs.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42,
                        help="Controls the K-fold split (passed into "
                             "build_dataloaders_kfold) AND model init/shuffling, unless "
                             "--init_seed overrides the latter. Two runs with the same "
                             "--fold but different --seed train on DIFFERENT subjects "
                             "(StratifiedGroupKFold's random_state=seed) -- NOT an ensemble "
                             "of the same split, a different split. For seed-ensembling one "
                             "fold, hold --seed fixed and vary --init_seed instead.")
    parser.add_argument("--init_seed", type=int, default=None,
                        help="If set, re-seeds numpy/torch with this value right before "
                             "model construction, after the K-fold split (still governed "
                             "by --seed) has been built. Lets an ensemble vary model "
                             "init + training-time shuffle/dropout across members while "
                             "every member trains on the identical train/val/test rows -- "
                             "required for soft-voting their predictions together. Default "
                             "None reproduces the original single-seed behaviour exactly.")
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

    # CVAE (Causal Autoencoder).
    parser.add_argument("--use_cvae", action="store_true",
                        help="Enable CVAE for missing modality reconstruction.")
    parser.add_argument("--cvae_joint_training", action="store_true",
                        help="Use real gradient-linked joint training (requires --use_cvae): "
                             "each batch, one modality is simulated missing and replaced by a "
                             "CVAE prior reconstruction that the classifier actually trains on, "
                             "so classification loss backprops into the CVAE. Without this flag "
                             "but with --use_cvae, falls back to the old weak-joint behavior "
                             "(losses summed, but classifier never sees CVAE output during "
                             "training) — kept for ablation comparison.")
    parser.add_argument("--cvae_joint_drop_pet_prob", type=float, default=0.3,
                        help="Per-batch probability of simulating PET missing (joint training only).")
    parser.add_argument("--cvae_joint_drop_mri_prob", type=float, default=0.3,
                        help="Per-batch probability of simulating MRI missing (joint training only).")
    parser.add_argument("--cvae_weight", type=float, default=0.1,
                        help="Weight of CVAE auxiliary loss in total training loss.")
    parser.add_argument("--cvae_beta", type=float, default=1.0,
                        help="KL divergence weight inside CVAE loss.")
    parser.add_argument("--cvae_gamma", type=float, default=0.1,
                        help="Decoupling regularization weight inside CVAE loss.")
    parser.add_argument("--cvae_latent_dim", type=int, default=64)
    parser.add_argument("--cvae_hidden_dim", type=int, default=256)

    # Distillation (v9). Teacher is produced offline (e.g. by a TabPFN out-of-fold
    # fit, run in an isolated venv -- see scratchpad/tabpfn_pilot) rather than here,
    # because it needs newer scikit-learn than requirements.txt pins for the rest of
    # this project. kd_probs_dir must contain ids_train.npy + teacher_train_probs.npy
    # for the SAME fold this run trains on -- nothing here checks that they match.
    parser.add_argument("--kd_weight", type=float, default=0.0,
                        help="Weight of the KD term KL(student fused probs || teacher "
                             "soft label) added to the classification loss. 0 disables it.")
    parser.add_argument("--kd_probs_dir", type=Path, default=None,
                        help="Directory with ids_train.npy and teacher_train_probs.npy for "
                             "this fold's train split. Required if --kd_weight > 0.")
    parser.add_argument("--kd_per_view", action="store_true",
                        help="Also apply the KD term to each active view's own alpha-derived "
                             "probabilities (PET/clinical/MRI), not just the fused output. "
                             "Off by default -- the original behaviour only reached the fused "
                             "probabilities, which never touched the per-modality evidence "
                             "heads EDL trains separately.")

    args = parser.parse_args()
    if args.cvae_joint_training and not args.use_cvae:
        raise ValueError("--cvae_joint_training requires --use_cvae.")
    if args.refit_on_train_val and args.normalize and args.fold < 0:
        # build_dataloaders() (the --fold -1 path) has no fit_stats_on option --
        # normalization is always fit on the original train split there, unlike
        # build_dataloaders_kfold() where fold_only_kwargs["fit_stats_on"] is set to
        # ("train", "val") below. Combining refit_on_train_val with --fold -1 would
        # silently train on train+val rows while z-score stats still came from train
        # alone -- exactly the "extra subjects only half used" problem this flag
        # exists to avoid. Fail fast instead of doing that silently; use K-fold
        # (--fold 0..n_splits-1) to get refit-on-train+val with matching stats.
        raise ValueError(
            "--refit_on_train_val --normalize requires --fold >= 0 (K-fold path): "
            "the single-split path has no way to fit normalization stats on train+val."
        )
    if args.kd_weight > 0 and args.kd_probs_dir is None:
        raise ValueError("--kd_weight > 0 requires --kd_probs_dir.")
    if args.use_tabpfn_embed and args.tabpfn_embed_dir is None:
        raise ValueError("--use_tabpfn_embed requires --tabpfn_embed_dir.")
    return args


def main():
    args = parse_args()

    _load_model_classes(args.model_version)

    # v7's class has no tokenizer switch, so leaving the argparse default at "ft" would make
    # a v7 run's recorded args claim a tokenizer it never used. Normalise before anything
    # copies vars(args) into results.json or the checkpoint.
    if args.model_version == "v7":
        args.tokenizer = "dense"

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
        pet_csv=args.pet_csv,
        clinical_csv=args.clinical_csv,
        mapping_csv=args.mapping_csv,
        data_dir=args.data_dir,
    )

    # Preprocessing that is fitted on a fold's training rows only exists on the K-fold path;
    # build_datasets() takes no such arguments and has no **kwargs, so passing them there
    # raises TypeError. (pca_variance used to be in the shared dict, which is why
    # `--fold -1` could not run at all.)
    fold_only_kwargs = dict(
        pca_variance=args.pca_variance,
        feature_budget=args.feature_budget,
        feature_select=args.feature_select,
    )

    if args.refit_on_train_val:
        # Normalisation and feature selection must be fitted on the rows the model trains
        # on, or the extra subjects are only half used.
        fold_only_kwargs["fit_stats_on"] = ("train", "val")

    if args.fold >= 0:
        dataset, subsets, loaders, split_info = build_dataloaders_kfold(
            n_splits=args.n_splits,
            fold=args.fold,
            **loader_kwargs,
            **fold_only_kwargs,
        )
    else:
        dataset, subsets, loaders, split_info = build_dataloaders(**loader_kwargs)

    if args.refit_on_train_val:
        # Concatenate the two Subsets rather than re-splitting, so the rows are exactly the
        # ones the first pass used for train and val — no new randomness enters here.
        from torch.utils.data import ConcatDataset, DataLoader
        combined = ConcatDataset([subsets["train"], subsets["val"]])
        loaders["train"] = DataLoader(combined, batch_size=args.batch_size, shuffle=True,
                                      num_workers=args.num_workers)
        # val is now part of training, so nothing may select on it.
        args.early_stop_patience = -1
        n_tr = len(subsets["train"])
        n_va = len(subsets["val"])
        print(f"REFIT on train+val: {n_tr} + {n_va} = {len(combined)} training rows "
              f"(+{n_va / n_tr:.0%}); epoch fixed at {args.epochs}, no early stopping, "
              f"no checkpoint selection — val metrics below are training-set metrics.")

    sample_batch = next(iter(loaders["train"]))
    pet_dim = sample_batch["pet_features"].shape[1]
    clinical_dim = sample_batch["clinical_features"].shape[1]
    mri_dim = sample_batch["mri_aseg_features"].shape[1]

    if args.init_seed is not None:
        # Split is already built and depends only on --seed (sklearn's own
        # random_state=seed, isolated from this global RNG state) -- from here on,
        # init_seed governs model init and every epoch's shuffle/dropout draws.
        set_seed(args.init_seed)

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
        # v7's class takes no `tokenizer` argument, so it is only passed to v8+. v8/v9
        # default to "ft"; "dense" there reproduces v7 bit for bit and is the control arm.
        **({"tokenizer": args.tokenizer} if args.model_version != "v7" else {}),
        # pool_tokens is v10+ only; v7/v8/v9's TabularTokenUDD.__init__ has no such kwarg.
        **({"pool_tokens": args.pool_tokens} if args.model_version in ("v10", "v11", "v12") else {}),
        # use_retrieval is v11-only.
        **({"use_retrieval": args.use_retrieval} if args.model_version == "v11" else {}),
        # use_tabpfn_embed is v12-only.
        **({"use_tabpfn_embed": args.use_tabpfn_embed} if args.model_version == "v12" else {}),
    ).to(device)

    if args.class_weighted:
        train_labels = torch.cat([b["label_code"] for b in loaders["train"]])
        counts = torch.bincount(train_labels, minlength=num_classes).float()
        model.class_weights = (counts.sum() / (num_classes * counts.clamp(min=1))).to(device)
        print(f"Class-weighted loss: counts={counts.tolist()}, "
              f"weights={[round(w, 3) for w in model.class_weights.tolist()]}")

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

    kd_teacher = None
    if args.kd_weight > 0:
        kd_teacher = load_kd_teacher(args.kd_probs_dir)
        print(f"KD enabled: weight={args.kd_weight}, teacher={args.kd_probs_dir} "
              f"({len(kd_teacher)} train rows)")

    tabpfn_embed_lookup = None
    if args.use_tabpfn_embed:
        tabpfn_embed_lookup = load_tabpfn_embed_lookup(args.tabpfn_embed_dir)
        print(f"TabPFN embedding view enabled: dir={args.tabpfn_embed_dir} "
              f"({len(tabpfn_embed_lookup)} rows across train+val+test)")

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
    results_path = args.output_dir / "results.json"
    val_predictions_path = args.output_dir / "val_predictions.csv"
    test_predictions_path = args.output_dir / "test_predictions.csv"

    best_val_acc = -1.0
    # Higher-is-better for every criterion except loss, so loss is negated and the same
    # comparison is used throughout. best_val_acc keeps its name and meaning (it is what the
    # log lines and results.json report); best_selection_score is what actually decides.
    best_selection_score = -float("inf")
    val_accuracy_history = []
    best_epoch = 0
    epochs_since_improvement = 0
    stopped_early = False
    history = []

    print("Model: tabular_token_udd (v7)")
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
        mode = "gradient-linked joint" if args.cvae_joint_training else "weak-joint (loss-summed only)"
        print(
            f"CVAE enabled [{mode}]: weight={args.cvae_weight}, beta={args.cvae_beta}, "
            f"gamma={args.cvae_gamma}, latent={args.cvae_latent_dim}, "
            f"hidden={args.cvae_hidden_dim}, params={cvae_params:,}"
        )
        if args.cvae_joint_training:
            print(
                f"  joint drop probs: pet={args.cvae_joint_drop_pet_prob}, "
                f"mri={args.cvae_joint_drop_mri_prob}"
            )

    for epoch in range(1, args.epochs + 1):
        if args.use_cvae and args.cvae_joint_training:
            train_metrics = train_one_epoch_cvae_joint(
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
                drop_pet_prob=args.cvae_joint_drop_pet_prob,
                drop_mri_prob=args.cvae_joint_drop_mri_prob,
                kd_teacher=kd_teacher,
                kd_weight=args.kd_weight,
                kd_per_view=args.kd_per_view,
                use_retrieval=args.use_retrieval,
                tabpfn_embed_lookup=tabpfn_embed_lookup,
            )
        else:
            train_metrics = train_one_epoch(
                model,
                loaders["train"],
                optimizer,
                device,
                num_classes,
                epoch,
                modality_mask,
                cvae_model=cvae_model,
                kd_teacher=kd_teacher,
                kd_weight=args.kd_weight,
                kd_per_view=args.kd_per_view,
                cvae_weight=args.cvae_weight,
                cvae_beta=args.cvae_beta,
                cvae_gamma=args.cvae_gamma,
                use_retrieval=args.use_retrieval,
                tabpfn_embed_lookup=tabpfn_embed_lookup,
            )
        val_metrics = evaluate(
            model,
            loaders["val"],
            device,
            num_classes,
            epoch=epoch,
            modality_mask=modality_mask,
            cvae_model=cvae_model,
            train_loader=loaders["train"],
            use_retrieval=args.use_retrieval,
                tabpfn_embed_lookup=tabpfn_embed_lookup,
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
        if args.log_test_curve:
            # Recorded for the retrospective comparison of selection rules only. Nothing
            # below reads these keys; the selection and early-stopping branches use
            # val_metrics exclusively.
            test_curve_metrics = evaluate(
                model, loaders["test"], device, num_classes, epoch, modality_mask,
                cvae_model=cvae_model if args.use_cvae else None,
                train_loader=loaders["train"], use_retrieval=args.use_retrieval,
                tabpfn_embed_lookup=tabpfn_embed_lookup,
            )
            for key in ("loss", "accuracy", "weighted_f1", "macro_f1", "auc"):
                row[f"test_curve_{key}"] = test_curve_metrics[key]

        history.append(row)

        val_accuracy_history.append(val_metrics["accuracy"])
        if args.selection_metric == "loss":
            selection_score = -val_metrics["loss"]
        elif args.selection_metric == "smoothed_accuracy":
            window = val_accuracy_history[-args.selection_smooth_k:]
            selection_score = sum(window) / len(window)
        else:
            selection_score = val_metrics[args.selection_metric]

        # In refit mode there is nothing left to select on, so the last epoch is the model.
        improved = True if args.refit_on_train_val else (selection_score > best_selection_score)
        epochs_since_improvement = 0 if improved else epochs_since_improvement + 1

        if improved:
            best_selection_score = selection_score
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            # split_info carries sample_df, the full sample table — identical for every
            # run of a given (dataset, label_mode) yet ~15 MB pickled into each one.
            # Only subject_sets is ever read back (the split-consistency assertions in
            # the evaluation notebooks), so the frame is dropped here.
            slim_split_info = {k: v for k, v in split_info.items() if k != "sample_df"}

            ckpt = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "selected_modalities": selected_modalities,
                    "modality_mask": modality_mask,
                    "label_map": label_map,
                    "class_names": class_names,
                    "class_ids": class_ids,
                    "label_mode": args.label_mode,
                    "split_info": slim_split_info,
                    "norm_stats": split_info.get("norm_stats"),
                    "pet_dim": pet_dim,
                    "clinical_dim": clinical_dim,
                    "mri_dim": mri_dim,
                    # Nothing else in the file records which model version produced
                    # these weights, and v7 and v8 have incompatible state_dict keys. Loaders
                    # should branch on this rather than on the directory name.
                    "model_version": args.model_version,
                    "tokenizer": args.tokenizer,
                    "feature_budget": args.feature_budget,
                    "feature_select_stats": split_info.get("feature_select_stats"),
            }
            if cvae_model is not None:
                ckpt["cvae_state_dict"] = cvae_model.state_dict()
            if args.save_optimizer_state:
                # Roughly 2x the model's size (Adam keeps two moments per parameter) and
                # read by nothing downstream — only useful to resume training mid-run.
                ckpt["optimizer_state_dict"] = optimizer.state_dict()
            torch.save(ckpt, best_model_path)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['weighted_f1']:.4f}"
        )

        if args.early_stop_patience > 0 and epochs_since_improvement >= args.early_stop_patience:
            stopped_early = True
            print(
                f"Early stop at epoch {epoch}: val_accuracy has not improved for "
                f"{epochs_since_improvement} epochs (best {best_val_acc:.4f} @ epoch {best_epoch})."
            )
            break

    if args.early_stop_patience > 0 and not stopped_early:
        # Worth knowing when tuning: the patience never fired, so the run may
        # have been cut short by --epochs rather than by convergence.
        print(
            f"Ran all {args.epochs} epochs without triggering early stop "
            f"(best {best_val_acc:.4f} @ epoch {best_epoch})."
        )

    save_history(history, history_path)

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if cvae_model is not None and "cvae_state_dict" in checkpoint:
        cvae_model.load_state_dict(checkpoint["cvae_state_dict"])

    val_metrics, val_true, val_pred, val_prob = evaluate(
        model,
        loaders["val"],
        device,
        num_classes,
        epoch=best_epoch,
        modality_mask=modality_mask,
        return_predictions=True,
        cvae_model=cvae_model,
        train_loader=loaders["train"],
        use_retrieval=args.use_retrieval,
                tabpfn_embed_lookup=tabpfn_embed_lookup,
    )
    test_metrics, test_true, test_pred, test_prob = evaluate(
        model,
        loaders["test"],
        device,
        num_classes,
        epoch=best_epoch,
        modality_mask=modality_mask,
        return_predictions=True,
        cvae_model=cvae_model,
        train_loader=loaders["train"],
        use_retrieval=args.use_retrieval,
                tabpfn_embed_lookup=tabpfn_embed_lookup,
    )
    save_confusion_matrix(val_true, val_pred, class_names, class_ids, val_confusion_path)
    save_confusion_matrix(test_true, test_pred, class_names, class_ids, test_confusion_path)

    # Per-sample probabilities: needed for reliability diagrams, temperature
    # scaling, and label-shift correction, none of which can be recovered from an
    # aggregated confusion matrix.
    save_predictions(val_true, val_pred, val_prob, class_names, val_predictions_path)
    save_predictions(test_true, test_pred, test_prob, class_names, test_predictions_path)

    # results.json: until now the UDD trainers only printed their test metrics, so
    # downstream notebooks had to back out accuracy from the confusion matrix — which
    # cannot recover ECE or Brier. Same filename/shape as the XGBoost and ClassicalML
    # trainers already write, so one parser reads every model family.
    with results_path.open("w") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "label_mode": args.label_mode,
                "fold": args.fold,
                "class_names": class_names,
                "best_epoch": best_epoch,
                "epochs_run": len(history),
                "stopped_early": stopped_early,
                "n_train": len(subsets["train"]),
                "n_val": len(subsets["val"]),
                "n_test": len(subsets["test"]),
                "args": {k: str(v) for k, v in vars(args).items()},
                "val": val_metrics,
                "test": test_metrics,
            },
            f,
            indent=2,
        )

    if args.discard_checkpoint:
        best_model_path.unlink(missing_ok=True)
        print(f"Discarded checkpoint (--discard_checkpoint): {best_model_path.name}")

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
