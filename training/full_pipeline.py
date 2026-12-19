"""Stepwise uncertainty-driven decision loop — the pipeline from proposal Figure 1.

Start from the clinical anchor. If the fused uncertainty is low enough, stop and answer.
Otherwise acquire the next-cheapest modality, audit it, fuse it, and re-check. A modality the
auditor flags as conflicting is replaced by a CAVE reconstruction rather than used raw.

    Stage 0   clinical only            -> y0, u0
              gate_clin2mri(u0) says stop?  -> answer y0,  cost = clinical
    Stage 1   acquire MRI
              auditor: homogeneous -> real MRI,  conflicting -> CAVE-reconstructed MRI
              fuse                     -> y1, u1
              gate_mri2pet(u1) says stop?   -> answer y1,  cost = clinical + MRI
    Stage 2   acquire PET, same audit/reconstruct
              fuse                     -> y2,      cost = all three

Two knobs control the loop, and both are swept rather than left at an arbitrary setting:
    threshold        cuts the acquisition gate -> how many subjects get a scan
    audit_mode /     cuts the SVM auditor      -> how often CAVE substitutes for a measurement
    audit_threshold
Neither had been tuned before: the v1 gate's output was squeezed into [0.369, 0.673], so a
uniform sweep of [0, 1] left only three usable points, and the auditor sat wherever
SVC.predict() happened to put it (69% of MRI flagged as conflicting).

Everything here is inference over frozen components; nothing is trained.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path
import importlib
import sys

import numpy as np
import torch

sys.path.append(str(P.DATA_LOADER))
sys.path.insert(0, str(P.GUIDE_MODEL))
sys.path.append(str(P.TRAINING))
sys.path.insert(0, str(P.TRAINING))

from dataloader import build_dataloaders_kfold
from train import compute_metrics, get_label_config

TabularTokenUDD = importlib.import_module("UDD_tabular_token").TabularTokenUDD
CausalFeatureReconstructor = importlib.import_module("CAVE").CausalFeatureReconstructor
SVMAuditor = importlib.import_module("svm_auditor").SVMAuditor
from gate_v2 import GateV2, build_gate_features
StepwiseGate = importlib.import_module("stepwise_gate").StepwiseGate

FLOW = P.THESIS_FLOW   # thesis-era components (gates, auditors) live under runs/final_flow

# Modality masks are [PET, clinical, MRI] — the order TabularTokenUDD expects.
MASK_CLINICAL = [False, True, False]
MASK_CLIN_MRI = [False, True, True]
MASK_ALL = [True, True, True]

FAMILY_CONFIG = {
    "tk1": {
        "ckpt_root": (P.RUNS / "checkpoints_binary_model_v3_norm_fold_tk1"),
        "prefix": "v3",
        # tk1 was trained without a CVAE, so reconstruction uses the separately trained one.
        "cvae": "standalone",
    },
    "v7joint": {
        "ckpt_root": (P.RUNS / "checkpoints_v7_cvae_joint"),
        "prefix": "v7joint",
        # v7joint carries the CVAE it was jointly trained with inside its own checkpoint.
        "cvae": "embedded",
    },
    # v7joint retrained on the MRI-free PET packages (data/mrifree_pet_packages/<cohort>_notracer).
    # Its gates live outside final_flow/components, and no SVM auditor is trained for it
    # (the gate sweep and the CVAE/zero/mask ablation never use the auditor).
    "v7joint_mrifree": {
        "ckpt_root": (P.RUNS / "mrifree_pet/checkpoints_v7_cvae_joint"),
        "prefix": "v7joint_mrifree",
        "cvae": "embedded",
        "components_root": (P.RUNS / "mrifree_pet/components"),
        "auditor": False,
    },
}

HYPER_TAG = "clinical_mri_pet_dim64_depth2_heads4_tok1_lr0.00005_bs32_drop0.2_seed42"
CVAE_ROOT = (P.RUNS / "cvae_checkpoints_v3")
CVAE_TAG = "lat64_hid256_ep1000_lr0.001_seed42"


def run_name(family, dataset, label_mode, fold):
    return f"{FAMILY_CONFIG[family]['prefix']}_{dataset}_label{label_mode}_{HYPER_TAG}_fold{fold}"


def component_paths(family, dataset, label_mode, fold, gate_version="v1"):
    """Every artefact one pipeline evaluation needs, so a caller can check them up front."""
    run = run_name(family, dataset, label_mode, fold)
    cfg = FAMILY_CONFIG[family]
    comp_root = cfg.get("components_root", FLOW / "components")
    if gate_version == "v2":
        gate_dir = comp_root / f"gates_v2_{family}"
        c2m, m2p = f"gate_clin2mri_v2_{run}.pt", f"gate_mri2pet_v2_{run}.pt"
    else:
        gate_dir = comp_root / f"gates_{family}"
        c2m, m2p = f"gate_clin2mri_{run}.pt", f"gate_mri2pet_{run}.pt"
    paths = {
        "udd": cfg["ckpt_root"] / run / "best_model.pt",
        "auditor": comp_root / f"svm_auditors_{family}" / f"svm_{run}.pkl",
        "gate_clin2mri": gate_dir / c2m,
        "gate_mri2pet": gate_dir / m2p,
    }
    if not cfg.get("auditor", True):
        del paths["auditor"]
    if cfg["cvae"] == "standalone":
        paths["cvae"] = (CVAE_ROOT / f"{dataset}_label{label_mode}_{CVAE_TAG}_fold{fold}"
                         / "best_cvae.pt")
    return paths


def load_components(family, dataset, label_mode, fold, device, gate_version="v1"):
    """Load the frozen UDD, CVAE, auditor and both gates for one combination.

    The dataloaders are rebuilt from the checkpoint's own args and then asserted against the
    subject_sets stored inside it. A silent split mismatch would inflate every number in this
    file rather than raising, which is exactly how an earlier ablation notebook went wrong.
    """
    paths = component_paths(family, dataset, label_mode, fold, gate_version)
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{family}/{dataset}/{label_mode}/fold{fold}: missing {missing}")

    ckpt = torch.load(paths["udd"], map_location="cpu", weights_only=False)
    args = ckpt["args"]

    udd = TabularTokenUDD(
        classes=len(ckpt["class_ids"]),
        pet_dim=ckpt["pet_dim"], clinical_dim=ckpt["clinical_dim"], mri_dim=ckpt["mri_dim"],
        dim=args["dim"], depth=args["depth"], heads=args["heads"],
        num_tokens=args["num_tokens"],
        lambda_epochs=args.get("lambda_epochs", 50),
        dropout_rate=args.get("dropout_rate", 0.1),
        attention_dropout=args.get("attention_dropout", 0.1),
    ).to(device)
    udd.load_state_dict(ckpt["model_state_dict"])
    udd.eval()

    if FAMILY_CONFIG[family]["cvae"] == "embedded":
        cvae_state = ckpt["cvae_state_dict"]
        latent = args.get("cvae_latent_dim", 64)
        hidden = args.get("cvae_hidden_dim", 256)
    else:
        cvae_ckpt = torch.load(paths["cvae"], map_location="cpu", weights_only=False)
        cvae_state = cvae_ckpt["model_state_dict"]
        latent = cvae_ckpt["args"]["latent_dim"]
        hidden = cvae_ckpt["args"]["hidden_dim"]

    cvae = CausalFeatureReconstructor(
        pet_dim=ckpt["pet_dim"], clinical_dim=ckpt["clinical_dim"], mri_dim=ckpt["mri_dim"],
        latent_dim=latent, hidden_dim=hidden, dropout=args.get("dropout_rate", 0.1),
    ).to(device)
    cvae.load_state_dict(cvae_state)
    # FeatureStandardizer.fitted is a plain attribute, not a registered buffer, so
    # load_state_dict never restores it. The mean/std buffers ARE saved, so whether fit()
    # ran is recoverable: an unfitted standardizer has std exactly all-ones. Without this
    # a CVAE trained with fit_standardizer() would silently run normalise/denormalise as
    # the identity at inference.
    for name in ("pet_std", "clinical_std", "mri_std"):
        module = getattr(cvae, name)
        module.fitted = not torch.allclose(module.std, torch.ones_like(module.std))
    cvae.eval()

    auditor = SVMAuditor.load(paths["auditor"]) if "auditor" in paths else None
    if gate_version == "v2":
        gate_c2m = GateV2.load(paths["gate_clin2mri"], device=device)
        gate_m2p = GateV2.load(paths["gate_mri2pet"], device=device)
    else:
        # StepwiseGate.load maps the state dict to `device` but leaves the module itself on
        # CPU, so it has to be moved explicitly. Done here rather than in stepwise_gate.py to
        # avoid changing behaviour for the existing callers of that shared module.
        gate_c2m = StepwiseGate.load(paths["gate_clin2mri"], device=device).to(device).eval()
        gate_m2p = StepwiseGate.load(paths["gate_mri2pet"], device=device).to(device).eval()

    _, _, loaders, split_info = build_dataloaders_kfold(
        label_map=ckpt["label_map"], n_splits=args["n_splits"], fold=args["fold"],
        dataset=args["dataset"],
        data_dir=Path(args["data_dir"]) if args.get("data_dir") else None,
        batch_size=32, shuffle_train=False, seed=args["seed"],
        normalize=args.get("normalize", False),
    )
    stored = ckpt["split_info"]["subject_sets"]
    for split in ("train", "val", "test"):
        assert set(stored[split]) == set(split_info["subject_sets"][split]), (
            f"split mismatch on {split} for {family}/{dataset}/{label_mode}/fold{fold} — "
            f"evaluation would not be on held-out data"
        )

    return {
        "gate_version": gate_version,
        "udd": udd, "cvae": cvae, "auditor": auditor,
        "gate_c2m": gate_c2m, "gate_m2p": gate_m2p,
        "loaders": loaders, "ckpt": ckpt,
        "class_ids": ckpt["class_ids"], "class_names": ckpt["class_names"],
    }


@torch.no_grad()
def _forward(udd, pet, clin, cmask, mri, mask):
    """Fused probabilities, fused uncertainty, and each view's own uncertainty.

    An inactive view reports uncertainty 1.0 — what an all-ones Dirichlet gives — so a
    not-yet-acquired modality reads identically wherever it appears.
    """
    evidence = udd.infer(pet, clin, cmask, mri, mask=mask)
    n_classes = udd.classes

    per_view = {}
    for idx, name in enumerate(("pet", "clinical", "mri")):
        if mask[idx]:
            alpha_v = evidence[idx] + 1
            per_view[name] = (n_classes / alpha_v.sum(dim=1)).view(-1)
        else:
            per_view[name] = torch.ones(clin.shape[0], device=clin.device)

    active = {}
    for view in range(3):
        if mask[view]:
            active[len(active)] = evidence[view] + 1
    alpha, uncertainty = udd.DS_Combin(active)
    probs = alpha / alpha.sum(dim=1, keepdim=True)
    return probs, uncertainty.view(-1), per_view


def _acquire(components, modality, pet, clin, cmask, mri, mask, device,
             audit_mode="auditor", audit_threshold=None, rng=None):
    """Decide whether the acquired modality is used as measured or reconstructed by CAVE.

    audit_mode isolates each part of the mechanism. The previous two-boolean version could
    not: CAVE only fires where the auditor objects, so disabling either flag collapsed to the
    same computation, and three of four "different" ablation arms produced identical numbers.

        "auditor"  the SVM decides; conflicts are reconstructed          (the full mechanism)
        "none"     everything is trusted as measured                     (no CAVE at all)
        "always"   everything is reconstructed, auditor ignored          (is CAVE any good?)
        "random"   flag the same FRACTION at random as the auditor does  (does it pick well?)
        "zero"     the SVM decides; conflicts are ZEROED, not reconstructed (is CAVE's
                   reconstruction itself doing anything, or would admitting "I don't trust
                   this" and treating it as unacquired do just as well or better?)

    "random" is the auditor's analogue of random_matched: it substitutes just as often, so any
    difference against "auditor" is attributable to *which* samples were chosen.

    audit_threshold, when given, replaces the SVM's built-in decision boundary with a cut on
    audit_proba. sklearn's SVC.predict() and predict_proba() can disagree — measured here as a
    median P(homogeneous) of 0.60 alongside only 31% predicted homogeneous — so sweeping the
    probability is the only way to control the substitution rate.
    """
    batch_size = clin.shape[0]
    raw = mri if modality == "mri" else pet
    all_false = torch.zeros(batch_size, dtype=torch.bool, device=device)

    if audit_mode == "none":
        return raw, torch.ones_like(all_false), all_false

    if audit_mode == "always":
        trusted = all_false.clone()
    elif audit_mode == "random":
        rate = components.get("audit_conflict_rate", {}).get(modality, 0.5)
        draw = torch.as_tensor(
            (rng if rng is not None else np.random.default_rng(0)).random(batch_size),
            device=device)
        trusted = draw >= rate
    else:
        if audit_threshold is None:
            verdict = components["auditor"].audit(
                components["udd"], pet, clin, cmask, mri, modality, device)
            trusted = torch.as_tensor(verdict, device=device).bool().view(-1)
        else:
            proba = components["auditor"].audit_proba(
                components["udd"], pet, clin, cmask, mri, modality, device)
            trusted = torch.as_tensor(np.asarray(proba).ravel(),
                                      device=device) >= audit_threshold

    if bool(trusted.all()):
        return raw, trusted, all_false

    replaced = ~trusted

    if audit_mode == "zero":
        # Same verdict (trusted/replaced) as "auditor", but a flagged sample gets zeros --
        # the same sentinel the rest of this codebase uses for "not acquired" -- instead of
        # CAVE's reconstruction. Note this only zeros the FEATURES; the caller still passes
        # mask=True for this modality (it WAS acquired), so DS_Combin does not treat it as
        # vacuous the way a genuinely unacquired view is -- this tests CAVE's reconstruction
        # against the naive zero-fill a flat/classical model would use, not against masking.
        zero = torch.zeros_like(raw)
        return torch.where(replaced.view(-1, 1), zero, raw), trusted, replaced

    kwargs = dict(pet_features=pet, mri_features=mri)
    kwargs["mri_features" if modality == "mri" else "pet_features"] = None
    recon = components["cvae"].reconstruct(clin, cmask, **kwargs)[modality]

    return torch.where(replaced.view(-1, 1), recon, raw), trusted, replaced


@torch.no_grad()
def run_pipeline(components, threshold, device, split="test",
                 audit_mode="auditor", audit_threshold=None, seed=0):
    """Run the full loop over one split and return one record per sample.

    threshold cuts the acquisition gate's output. It may be a single float applied to both
    gates, or a {"c2m": float, "m2p": float} mapping. The two gates see different inputs and
    so land on different score distributions, which means one shared number sits at a
    different quantile in each; pass the mapping to cut each gate at its own quantile.
    With v2 gates the useful range is read off the gate's own distribution rather than
    assumed — see gate_thresholds_from_quantiles().
    """
    if isinstance(threshold, dict):
        t_c2m, t_m2p = threshold["c2m"], threshold["m2p"]
    else:
        t_c2m = t_m2p = threshold
    udd = components["udd"]
    gate_version = components.get("gate_version", "v1")
    rng = np.random.default_rng(seed)
    records = []

    for batch in components["loaders"][split]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)
        labels = batch["label_code"].to(device)
        n = labels.shape[0]

        zero_pet, zero_mri = torch.zeros_like(pet), torch.zeros_like(mri)

        # Stage 0 — clinical anchor only.
        p0, u0, v0 = _forward(udd, zero_pet, clin, cmask, zero_mri, MASK_CLINICAL)
        if gate_version == "v2":
            feat0 = build_gate_features(p0, u0, v0)
            continue_to_mri = components["gate_c2m"].decide(feat0, t_c2m).view(-1)
        else:
            continue_to_mri = components["gate_c2m"].decide(u0.view(-1, 1), p0, t_c2m).view(-1)

        # Stage 1 — acquire MRI, audit it, fuse.
        mri_in, mri_trusted, mri_replaced = _acquire(
            components, "mri", pet, clin, cmask, mri, MASK_CLIN_MRI, device,
            audit_mode, audit_threshold, rng)
        p1, u1, v1 = _forward(udd, zero_pet, clin, cmask, mri_in, MASK_CLIN_MRI)
        if gate_version == "v2":
            feat1 = build_gate_features(p1, u1, v1)
            continue_to_pet = components["gate_m2p"].decide(feat1, t_m2p).view(-1)
        else:
            continue_to_pet = components["gate_m2p"].decide(u1.view(-1, 1), p1, t_m2p).view(-1)

        # Stage 2 — acquire PET, audit it, fuse. MRI keeps whatever stage 1 settled on.
        pet_in, pet_trusted, pet_replaced = _acquire(
            components, "pet", pet, clin, cmask, mri_in, MASK_ALL, device,
            audit_mode, audit_threshold, rng)
        p2, _, _ = _forward(udd, pet_in, clin, cmask, mri_in, MASK_ALL)

        for i in range(n):
            if not bool(continue_to_mri[i]):
                stage, n_modalities, probs = "clinical", 1, p0[i]
            elif not bool(continue_to_pet[i]):
                stage, n_modalities, probs = "clinical+MRI", 2, p1[i]
            else:
                stage, n_modalities, probs = "clinical+MRI+PET", 3, p2[i]

            records.append({
                "label": int(labels[i]),
                "stage": stage,
                "n_modalities": n_modalities,
                "used_mri": int(n_modalities >= 2),
                "used_pet": int(n_modalities >= 3),
                "pred": int(probs.argmax()),
                "correct": int(int(probs.argmax()) == int(labels[i])),
                "prob": probs.cpu().numpy(),
                "u_clinical": float(u0[i]),
                "u_clin_mri": float(u1[i]),
                # Audit outcomes are recorded for every sample, including those that stopped
                # before the modality was actually acquired — filter on n_modalities when
                # reporting audit rates.
                "mri_trusted": int(mri_trusted[i]),
                "mri_replaced": int(mri_replaced[i]),
                "pet_trusted": int(pet_trusted[i]),
                "pet_replaced": int(pet_replaced[i]),
                "pred_clinical": int(p0[i].argmax()),
                "pred_clin_mri": int(p1[i].argmax()),
                "pred_full": int(p2[i].argmax()),
            })

    return records


def summarise(records, num_classes):
    """Collapse per-sample records into the accuracy / cost numbers the paper reports."""
    labels = np.array([r["label"] for r in records])
    preds = np.array([r["pred"] for r in records])
    probs = np.stack([r["prob"] for r in records])

    metrics = compute_metrics(labels, preds, probs, num_classes)
    counts = np.bincount(labels, minlength=num_classes)

    out = {
        "n_samples": len(records),
        # Cost, stated without any price assumption: what fraction of subjects needed a scan.
        "mri_usage": float(np.mean([r["used_mri"] for r in records])),
        "pet_usage": float(np.mean([r["used_pet"] for r in records])),
        "mean_modalities": float(np.mean([r["n_modalities"] for r in records])),
        "majority_baseline": float(counts.max() / counts.sum()),
    }
    for stage in ("clinical", "clinical+MRI", "clinical+MRI+PET"):
        out[f"stop_{stage}"] = float(np.mean([r["stage"] == stage for r in records]))

    acquired_mri = [r for r in records if r["n_modalities"] >= 2]
    acquired_pet = [r for r in records if r["n_modalities"] >= 3]
    out["mri_audit_conflict_rate"] = (
        float(np.mean([1 - r["mri_trusted"] for r in acquired_mri])) if acquired_mri else float("nan"))
    out["pet_audit_conflict_rate"] = (
        float(np.mean([1 - r["pet_trusted"] for r in acquired_pet])) if acquired_pet else float("nan"))

    out.update(metrics)
    return out


def control_baselines(records, num_classes, seed=42):
    """Reference points the stepwise curve has to be judged against.

    always_full / always_clinical bound the achievable range. random_matched is the one that
    matters: it stops the same fraction of subjects but chooses them at random, so if the
    learned gates cannot beat it then the uncertainty signal is not selecting anybody useful
    and the whole mechanism is decorative.
    """
    labels = np.array([r["label"] for r in records])
    rng = np.random.default_rng(seed)
    out = {}

    for name, key in [("always_clinical", "pred_clinical"),
                      ("always_clin_mri", "pred_clin_mri"),
                      ("always_full", "pred_full")]:
        preds = np.array([r[key] for r in records])
        out[name] = float((preds == labels).mean())

    stages = np.array([r["n_modalities"] for r in records])
    shuffled = rng.permutation(stages)
    preds = np.array([
        r["pred_clinical"] if s == 1 else (r["pred_clin_mri"] if s == 2 else r["pred_full"])
        for r, s in zip(records, shuffled)
    ])
    out["random_matched"] = float((preds == labels).mean())
    out["random_matched_mri_usage"] = float((shuffled >= 2).mean())
    out["random_matched_pet_usage"] = float((shuffled >= 3).mean())
    return out


@torch.no_grad()
def gate_thresholds_from_quantiles(components, device, quantiles, split="val"):
    """Turn the gate's own output distribution into thresholds that hit target usage rates.

    Sweeping a threshold uniformly over [0, 1] is blind wherever the gate does not put mass.
    The v1 gate output spans only [0.369, 0.673] on ADNI, so eight of eleven uniform steps
    changed nothing at all and everything happened between 0.4 and 0.6.

    Cutting at a quantile of the gate's output instead makes the cost axis evenly spaced by
    construction: the q-th quantile lets through 1-q of subjects. Quantiles are read from the
    VALIDATION split and applied to test, so the operating point is never chosen on the data
    it is reported on.
    """
    udd = components["udd"]
    gate_version = components.get("gate_version", "v1")
    scores = {"c2m": [], "m2p": []}

    for batch in components["loaders"][split]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)
        zero_pet, zero_mri = torch.zeros_like(pet), torch.zeros_like(mri)

        p0, u0, v0 = _forward(udd, zero_pet, clin, cmask, zero_mri, MASK_CLINICAL)
        p1, u1, v1 = _forward(udd, zero_pet, clin, cmask, mri, MASK_CLIN_MRI)

        if gate_version == "v2":
            s0 = components["gate_c2m"](build_gate_features(p0, u0, v0))
            s1 = components["gate_m2p"](build_gate_features(p1, u1, v1))
        else:
            s0 = components["gate_c2m"](u0.view(-1, 1), p0)
            s1 = components["gate_m2p"](u1.view(-1, 1), p1)
        scores["c2m"].append(s0.cpu().numpy())
        scores["m2p"].append(s1.cpu().numpy())

    out = {}
    for key, vals in scores.items():
        v = np.concatenate(vals)
        # Pad the ends so the extreme quantiles genuinely degenerate to always/never.
        out[key] = [float(np.quantile(v, q)) if 0 < q < 1
                    else (float(v.min()) - 1e-6 if q <= 0 else float(v.max()) + 1e-6)
                    for q in quantiles]
    return out


@torch.no_grad()
def audit_thresholds_from_quantiles(components, device, quantiles, split="val"):
    """Same idea for the auditor: cut audit_proba at quantiles to control substitution rate.

    Needed because SVC.predict() and SVC.predict_proba() disagree — the hard decision flags
    69% of MRI as conflicting while the median P(homogeneous) is 0.60 — so the built-in
    boundary is an arbitrary operating point rather than a chosen one.
    """
    probs = {"mri": [], "pet": []}
    for batch in components["loaders"][split]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)
        for modality in ("mri", "pet"):
            pr = components["auditor"].audit_proba(
                components["udd"], pet, clin, cmask, mri, modality, device)
            probs[modality].append(np.asarray(pr).ravel())

    out = {}
    for modality, vals in probs.items():
        v = np.concatenate(vals)
        out[modality] = [float(np.quantile(v, q)) if 0 < q < 1
                         else (float(v.min()) - 1e-6 if q <= 0 else float(v.max()) + 1e-6)
                         for q in quantiles]
    return out
