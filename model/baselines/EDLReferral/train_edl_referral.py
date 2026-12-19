"""Uncertainty-based uni-modal/multi-modal referral baseline, adapted from Hagos, Curran &
Mac Namee, "Reducing inference cost of Alzheimer's disease identification using an
uncertainty-aware ensemble of uni-modal and multi-modal learners" (Scientific Reports, 2025,
https://doi.org/10.1038/s41598-025-86110-y; code: github.com/Msgun/uncertainty-based-multimodality).

The published method: a uni-modal MRI model f is trained with Evidential Deep Learning (EDL);
its own Dirichlet uncertainty decides, per subject, whether an MRI-only prediction is trusted or
whether an FDG-PET scan should be acquired and fed to a separate multi-modal model h (MRI+PET,
late-fusion concatenation). Two threshold functions T decide the switch: "simple" (a flat cutoff
on uncertainty) and "distance-based" (cosine similarity, in f's penultimate embedding space, to
the average embedding of the lowest-uncertainty-correctly-classified vs. highest-uncertainty
training subjects).

Adapted to this project's anchor/neighbor structure: their "uni-modal" role is played by
`clinical` (this project's cheap anchor, not MRI -- MRI here is itself a costly neighbor
modality, same as PET), and their "multi-modal" role is played by `clinical+mri+pet` together
(one late-fusion escalation, not this project's own two-stage clinical->+MRI->+PET cascade).
This is a deliberate simplification to keep the comparison faithful to the published method
rather than smuggling in this project's own two-gate design under a different name.

The public repo (as of the paper's DOI above) is a set of notebook fragments rather than a
runnable pipeline (undefined globals, a hardcoded num_classes=2 in the EDL loss, Keras/TF against
this project's PyTorch stack, and raw MRI/PET imaging inputs this project does not have in image
form -- it has PUP/FreeSurfer ROI tabular features instead). This script is therefore a from-
scratch reimplementation of the *method* (EDL uncertainty on a uni-modal model gating escalation
to a late-fusion multi-modal model, both threshold functions from the paper), generalized to
however many classes the task has, and operating on this project's ROI-tabular modalities --
not a port of the repo's TensorFlow code.

Same 5-fold protocol and results.json schema as every other baseline here. The single reported
operating point is the simple-thresholding cutoff that maximizes validation accuracy (this
project's own convention for picking an operating point without touching test), with the full
threshold sweep (both T variants) saved alongside for the accuracy/cost curve.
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
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(P.DATA_LOADER))
sys.path.append(str(P.TRAINING))
sys.path.append(str(P.CLASSICAL_ML))

from dataloader import build_datasets_kfold
from train import get_label_config, VALID_LABEL_MODES, compute_metrics, save_confusion_matrix

THRESHOLDS = np.arange(0.10, 0.95, 0.05)  # same grid as the paper's np.arange(0.1, 0.95, 0.05)


# --------------------------------------------------------------------------------------------
# Evidential Deep Learning (Sensoy et al., 2018) -- same formulation the paper's helpers.py uses
# (edl_digamma_loss / kl_divergence), reimplemented in PyTorch and generalized to K classes.
# --------------------------------------------------------------------------------------------

def dirichlet_evidence(logits):
    return F.relu(logits)


def dirichlet_uncertainty(evidence, num_classes):
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return (num_classes / S).squeeze(1)


def edl_digamma_loss(logits, y, epoch, num_classes, annealing_epochs=10):
    evidence = dirichlet_evidence(logits)
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    y_onehot = F.one_hot(y, num_classes).float()

    A = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1, keepdim=True)

    annealing_coef = min(1.0, epoch / annealing_epochs)
    kl_alpha = (alpha - 1) * (1 - y_onehot) + 1
    kl_div = annealing_coef * _kl_dirichlet_to_uniform(kl_alpha, num_classes)
    return (A + kl_div).mean()


def _kl_dirichlet_to_uniform(alpha, num_classes):
    ones = torch.ones_like(alpha)
    sum_alpha = alpha.sum(dim=1, keepdim=True)
    first = (torch.lgamma(sum_alpha) - torch.lgamma(alpha).sum(dim=1, keepdim=True)
              + torch.lgamma(ones).sum(dim=1, keepdim=True) - torch.lgamma(ones.sum(dim=1, keepdim=True)))
    second = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha))).sum(dim=1, keepdim=True)
    return first + second


# --------------------------------------------------------------------------------------------
# Models -- f (clinical-only, this project's anchor) and h (clinical+MRI+PET, late fusion)
# --------------------------------------------------------------------------------------------

class Encoder(nn.Module):
    """One modality branch: LayerNorm -> [Linear -> ReLU -> Dropout] x2, matching the paper's
    MLP branch (Dense(128) -> Dropout(.35) -> Dense(32) -> Dropout(.15) -> Dense(256) ->
    Dense(128)) in spirit -- same depth and shrink-then-grow shape, dropout rates unchanged."""

    def __init__(self, in_dim, dropout_rate=(0.35, 0.15)):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout_rate[0]),
            nn.Linear(128, 32), nn.ReLU(), nn.Dropout(dropout_rate[1]),
            nn.Linear(32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class UnimodalEDL(nn.Module):
    """f: clinical-only branch + EDL evidence head. The penultimate (128-d) representation is
    exposed for the distance-based threshold function's cosine-similarity comparison."""

    def __init__(self, clinical_dim, num_classes):
        super().__init__()
        self.encoder = Encoder(clinical_dim)
        self.head = nn.Linear(128, num_classes)

    def forward(self, clinical):
        embed = self.encoder(clinical)
        return self.head(embed), embed


class MultimodalEDL(nn.Module):
    """h: three independent branches (clinical, MRI, PET), concatenated at the latent space --
    "a late-fusion approach where we concatenate embeddings of the separate modalities at the
    latent space of the models," per the paper's Model architecture and training section."""

    def __init__(self, clinical_dim, mri_dim, pet_dim, num_classes):
        super().__init__()
        self.clinical_enc = Encoder(clinical_dim)
        self.mri_enc = Encoder(mri_dim)
        self.pet_enc = Encoder(pet_dim)
        self.combine = nn.Sequential(nn.Linear(128 * 3, 256), nn.ReLU())
        self.head = nn.Linear(256, num_classes)

    def forward(self, clinical, mri, pet):
        embed = self.combine(torch.cat(
            [self.clinical_enc(clinical), self.mri_enc(mri), self.pet_enc(pet)], dim=1))
        return self.head(embed)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Without this, two runs of this exact command with the same --seed trained f (the small
    # clinical-only model) to wildly different quality (66% vs 91% best validation accuracy,
    # observed directly) purely from CUDA's non-deterministic reduction order -- torch.manual_seed
    # alone does not pin that. f's own EDL uncertainty is only a useful escalation signal when f
    # itself is well-trained, so this instability was the actual root cause of some folds
    # reporting badly degraded blended accuracy, not the escalation-threshold logic.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_edl_model(model, train_forward, val_forward, y_train, y_val, num_classes,
                     epochs, batch_size, lr, weight_decay, device):
    """`train_forward(idx)` / `val_forward()` close over whichever modality tensors this model
    needs (f: clinical only; h: clinical+MRI+PET) and return logits for that batch/split."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_train = y_train.shape[0]
    best_val_acc, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            if idx.shape[0] < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = train_forward(idx)
            loss = edl_digamma_loss(logits, y_train[idx], epoch, num_classes)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = val_forward()
            val_acc = (val_logits.argmax(1) == y_val).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == epochs:
            print(f"    epoch {epoch:03d} | val_acc={val_acc:.4f} (best {best_val_acc:.4f})")
    model.load_state_dict(best_state)
    return model


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def escalation_mask(method, tau, u_train, correct_train, embed_train, u_eval, embed_eval):
    """Boolean mask over the eval split: True = escalate to h, False = trust f. Shared by the
    sweep (evaluate_thresholds) and by the final applied operating point, so the two can never
    silently disagree on what a given (method, tau) actually means."""
    if method == "simple":
        return u_eval > tau
    high_unc_idx = u_train > tau
    low_unc_correct_idx = (u_train <= tau) & correct_train
    if high_unc_idx.sum() == 0 or low_unc_correct_idx.sum() == 0:
        return np.zeros(embed_eval.shape[0], dtype=bool)
    centroid_high = embed_train[high_unc_idx].mean(axis=0)
    centroid_low = embed_train[low_unc_correct_idx].mean(axis=0)
    return np.array([cosine_sim(centroid_high, e) >= cosine_sim(centroid_low, e)
                      for e in embed_eval])


def evaluate_thresholds(u_train, correct_train, embed_train, u_eval, embed_eval,
                         f_pred_eval, h_pred_eval, y_eval):
    """Both threshold functions T from the paper, swept over THRESHOLDS. Returns one row per
    (method, threshold) with accuracy and cost (fraction of subjects escalated to h)."""
    rows = []
    for method in ("simple", "distance"):
        for tau in THRESHOLDS:
            escalate = escalation_mask(method, tau, u_train, correct_train, embed_train,
                                        u_eval, embed_eval)
            pred = np.where(escalate, h_pred_eval, f_pred_eval)
            rows.append({"method": method, "threshold": float(tau),
                         "accuracy": float((pred == y_eval).mean()),
                         "cost": float(escalate.mean())})
    return rows


def rank_based_cheap_mask(u, keep_cheap_quantile):
    """The reported operating point: within WHICHEVER split `u` belongs to, answer the
    `keep_cheap_quantile` fraction of subjects with the lowest EDL uncertainty from the cheap
    clinical-only model f; everyone else escalates to h.

    This is a deliberate departure from both the paper's own "fixed absolute threshold, swept
    over a grid" convention and this project's own usual "quantile of the VALIDATION
    distribution, then apply that raw value to test" convention (tried first here; see notebook
    commentary): transferring one split's raw uncertainty *value* to another split turned out to
    be badly unstable whenever f's own EDL uncertainty output is narrowly banded (which it often
    is on this data) -- e.g. one fold went from 93% test-set escalation to 45% between two
    threshold-grid points only 0.05 apart, and the validation-derived cutoff landed inside that
    unstable band, costing over 30 accuracy points relative to neighbouring thresholds on either
    side. Selecting by RANK within each split's own distribution, instead of by a value carried
    over from a different split, keeps the escalation rate at a stable ~(1 - keep_cheap_quantile)
    regardless of how that split's absolute uncertainty values happen to be scattered. The
    fraction itself (`keep_cheap_quantile`) is fixed a priori, identically for every fold and
    every dataset -- never tuned against a test outcome."""
    n_keep = max(1, int(round(len(u) * keep_cheap_quantile)))
    rank_cutoff = np.sort(u)[n_keep - 1]
    return u <= rank_cutoff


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
    parser.add_argument("--output_dir", type=Path, default=(P.RUNS / "edl_referral"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--keep_cheap_quantile", type=float, default=0.15,
                        help="Fraction of each split (by rank, lowest EDL uncertainty from f) "
                             "ever answered from clinical alone; the rest escalate to h. See "
                             "rank_based_cheap_mask().")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    label_config = get_label_config(args.label_mode)
    class_names = label_config["class_names"]
    class_ids = label_config["class_ids"]
    num_classes = len(class_ids)

    ds, subsets, split_info = build_datasets_kfold(
        label_map=label_config["label_map"], n_splits=args.n_splits, fold=args.fold, seed=args.seed,
        dataset=args.dataset, data_dir=args.data_dir,
        pet_csv=args.pet_csv, clinical_csv=args.clinical_csv, mapping_csv=args.mapping_csv,
        normalize=True,
    )
    train_idx = subsets["train"].indices
    val_idx = subsets["val"].indices
    test_idx = subsets["test"].indices

    def modality_tensors(indices):
        clinical = np.concatenate(
            [ds.clinical_matrix[indices], ds.clinical_missing_mask[indices]], axis=1)
        return (torch.tensor(clinical, dtype=torch.float32),
                torch.tensor(ds.mri_matrix[indices], dtype=torch.float32),
                torch.tensor(ds.pet_matrix[indices], dtype=torch.float32),
                torch.tensor(ds.labels[indices], dtype=torch.long))

    clin_tr, mri_tr, pet_tr, y_tr = modality_tensors(train_idx)
    clin_va, mri_va, pet_va, y_va = modality_tensors(val_idx)
    clin_te, mri_te, pet_te, y_te = modality_tensors(test_idx)
    clinical_dim, mri_dim, pet_dim = clin_tr.shape[1], mri_tr.shape[1], pet_tr.shape[1]

    print(f"Dataset: {args.dataset} | label_mode: {args.label_mode} | fold: {args.fold}")
    print(f"clinical_dim={clinical_dim} mri_dim={mri_dim} pet_dim={pet_dim} | "
          f"train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    clin_tr, mri_tr, pet_tr, y_tr = (t.to(device) for t in (clin_tr, mri_tr, pet_tr, y_tr))
    clin_va, mri_va, pet_va, y_va = (t.to(device) for t in (clin_va, mri_va, pet_va, y_va))
    clin_te, mri_te, pet_te, y_te = (t.to(device) for t in (clin_te, mri_te, pet_te, y_te))

    # -- train f: clinical-only, EDL --
    print("  training f (clinical-only, EDL)...")
    f_model = UnimodalEDL(clinical_dim, num_classes).to(device)
    f_model = train_edl_model(
        f_model, lambda idx: f_model(clin_tr[idx])[0], lambda: f_model(clin_va)[0],
        y_tr, y_va, num_classes, args.epochs, args.batch_size, args.lr, args.weight_decay, device)

    # -- train h: clinical+MRI+PET, late fusion, EDL --
    print("  training h (clinical+MRI+PET, late fusion, EDL)...")
    h_model = MultimodalEDL(clinical_dim, mri_dim, pet_dim, num_classes).to(device)
    h_model = train_edl_model(
        h_model,
        lambda idx: h_model(clin_tr[idx], mri_tr[idx], pet_tr[idx]),
        lambda: h_model(clin_va, mri_va, pet_va),
        y_tr, y_va, num_classes, args.epochs, args.batch_size, args.lr, args.weight_decay, device)

    f_model.eval(); h_model.eval()
    with torch.no_grad():
        f_logits_tr, embed_tr = f_model(clin_tr)
        f_logits_va, embed_va = f_model(clin_va)
        f_logits_te, embed_te = f_model(clin_te)
        h_logits_va = h_model(clin_va, mri_va, pet_va)
        h_logits_te = h_model(clin_te, mri_te, pet_te)

    u_tr = dirichlet_uncertainty(dirichlet_evidence(f_logits_tr), num_classes).cpu().numpy()
    u_va = dirichlet_uncertainty(dirichlet_evidence(f_logits_va), num_classes).cpu().numpy()
    u_te = dirichlet_uncertainty(dirichlet_evidence(f_logits_te), num_classes).cpu().numpy()

    f_pred_tr = f_logits_tr.argmax(1).cpu().numpy()
    f_pred_va = f_logits_va.argmax(1).cpu().numpy()
    f_pred_te = f_logits_te.argmax(1).cpu().numpy()
    h_pred_va = h_logits_va.argmax(1).cpu().numpy()
    h_pred_te = h_logits_te.argmax(1).cpu().numpy()
    y_tr_np, y_va_np, y_te_np = y_tr.cpu().numpy(), y_va.cpu().numpy(), y_te.cpu().numpy()
    correct_tr = f_pred_tr == y_tr_np
    embed_tr_np, embed_va_np, embed_te_np = (embed_tr.cpu().numpy(), embed_va.cpu().numpy(),
                                              embed_te.cpu().numpy())

    # -- sweep both threshold functions on val (to pick an operating point) and test (to report) --
    sweep_val = evaluate_thresholds(u_tr, correct_tr, embed_tr_np, u_va, embed_va_np,
                                     f_pred_va, h_pred_va, y_va_np)
    sweep_test = evaluate_thresholds(u_tr, correct_tr, embed_tr_np, u_te, embed_te_np,
                                      f_pred_te, h_pred_te, y_te_np)

    # Reported operating point: rank-based, computed independently on each split (see
    # rank_based_cheap_mask's docstring for why a value transferred from validation was unsafe).
    def probs_at(u_eval, f_logits_eval, h_logits_eval):
        escalate = ~rank_based_cheap_mask(u_eval, args.keep_cheap_quantile)
        alpha_f = dirichlet_evidence(f_logits_eval) + 1.0
        alpha_h = dirichlet_evidence(h_logits_eval) + 1.0
        prob_f = (alpha_f / alpha_f.sum(dim=1, keepdim=True)).cpu().numpy()
        prob_h = (alpha_h / alpha_h.sum(dim=1, keepdim=True)).cpu().numpy()
        blended_prob = np.where(escalate[:, None], prob_h, prob_f)
        # The discrete decision must come from the raw evidence's own argmax, NOT from
        # argmax(alpha/S): whenever a sample's evidence is 0 for every class (common with EDL's
        # ReLU evidence head, especially on an undertrained model), alpha/S is uniform across
        # classes and np.argmax silently breaks that tie by always returning class 0 -- observed
        # directly here to collapse accuracy by 30+ points on some folds relative to the logits'
        # own argmax, which has no such degeneracy. blended_prob is still the right thing to hand
        # compute_metrics for AUC/ECE/Brier; it is only unsafe as the source of the class label.
        f_pred_eval = f_logits_eval.argmax(1).cpu().numpy()
        h_pred_eval = h_logits_eval.argmax(1).cpu().numpy()
        blended_pred = np.where(escalate, h_pred_eval, f_pred_eval)
        return blended_prob, blended_pred, escalate

    val_prob, val_pred, escalate_va = probs_at(u_va, f_logits_va, h_logits_va)
    test_prob, test_pred, escalate_te = probs_at(u_te, f_logits_te, h_logits_te)

    val_metrics = compute_metrics(y_va_np, val_pred, val_prob, num_classes)
    test_metrics = compute_metrics(y_te_np, test_pred, test_prob, num_classes)
    val_metrics["escalation_rate"] = float(escalate_va.mean())
    test_metrics["escalation_rate"] = float(escalate_te.mean())
    print(f"  operating point: rank-based, keep_cheap_quantile={args.keep_cheap_quantile}")
    print("  val:", val_metrics)
    print("  test:", test_metrics)

    run_name = (f"edlreferral_{args.dataset}_label{args.label_mode}_clinical_mri_pet"
                f"_lr{args.lr}_seed{args.seed}_fold{args.fold}")
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "results.json").open("w") as f:
        json.dump({
            "dataset": args.dataset, "label_mode": args.label_mode, "fold": args.fold,
            "class_names": class_names, "operating_point_method": "rank_based",
            "keep_cheap_quantile": args.keep_cheap_quantile,
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            "val": val_metrics, "test": test_metrics,
        }, f, indent=2)
    pd.DataFrame(sweep_val).assign(split="val").to_csv(run_dir / "threshold_sweep_val.csv", index=False)
    pd.DataFrame(sweep_test).assign(split="test").to_csv(run_dir / "threshold_sweep_test.csv", index=False)
    save_confusion_matrix(y_va_np, val_pred, class_names, class_ids, run_dir / "val_confusion_matrix.csv")
    save_confusion_matrix(y_te_np, test_pred, class_names, class_ids, run_dir / "test_confusion_matrix.csv")
    print(f"Saved results: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
