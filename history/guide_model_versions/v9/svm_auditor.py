"""SVM-based causal auditor gate for the UDD framework.

Position in the pipeline (Section 4.5 of proposal):
    u >= t  →  acquire neighbor N(x)  →  SVM audit
                                         ├─ p=1 (homogeneous) → use raw N(x)
                                         └─ p=0 (conflicting) → CVAE reconstructs G*s

Feature vector I = [Δ(x), S_var, self_conf, neighbor_conf]
    Δ(x)          : (n_classes,) predictive shift  ŷ - ŷ⁰
    S_var         : (n_classes,) class-wise variance across K MC dropout passes
    self_conf     : scalar       1 - u_clinical
    neighbor_conf : scalar       1 - u_fused

Training label p:
    p = 1  if argmax(ŷ_with_modality) == ground_truth z  (modality improves/maintains)
    p = 0  otherwise                                       (modality conflicts)

One SVMAuditor is trained per fold on that fold's training split.
"""

import numpy as np
import torch
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


# Modality order in UDD: [PET=0, clinical=1, MRI=2]
_MASK_CLINICAL_ONLY = [False, True, False]
_MASK_CLINICAL_MRI  = [False, True, True]
_MASK_CLINICAL_PET  = [True,  True, False]

MODALITY_MASKS = {
    "mri": _MASK_CLINICAL_MRI,
    "pet": _MASK_CLINICAL_PET,
}


class SVMAuditor:
    """SVM causal audit gate trained on one UDD fold.

    Args:
        n_classes:  number of diagnostic classes (2 or 3)
        n_mc:       K Monte Carlo dropout passes for S_var estimation
        svm_C:      SVM regularisation parameter C
        svm_gamma:  RBF kernel bandwidth ('scale' = sklearn auto)
    """

    def __init__(self, n_classes, n_mc=10, svm_C=1.0, svm_gamma="scale"):
        self.n_classes = n_classes
        self.n_mc      = n_mc
        self.svm       = SVC(
            kernel="rbf", C=svm_C, gamma=svm_gamma,
            probability=True, class_weight="balanced",
        )
        self.scaler = StandardScaler()
        self.fitted = False

    # ── low-level UDD helpers ─────────────────────────────────────────────────

    def _ds_fuse(self, udd_model, evidence, mask):
        """DS-combine active modality evidences. Returns (probs (B,K), u (B,1))."""
        active_alpha = {}
        for i in range(3):
            if mask[i]:
                active_alpha[len(active_alpha)] = evidence[i] + 1
        fused_alpha, fused_u = udd_model.DS_Combin(active_alpha)
        probs = fused_alpha / fused_alpha.sum(dim=1, keepdim=True)
        return probs, fused_u

    @torch.no_grad()
    def _eval_fwd(self, udd_model, pet, clin, cmask, mri, mask):
        """Single eval-mode forward. Returns (probs, u)."""
        udd_model.eval()
        ev = udd_model.infer(pet, clin, cmask, mri, mask=mask)
        return self._ds_fuse(udd_model, ev, mask)

    def _mc_svar(self, udd_model, pet, clin, cmask, mri, mask, probs_base):
        """K stochastic forward passes (dropout-on).

        Returns per-class variance of (ŷ_k - ŷ⁰) across K passes, shape (B, n_classes).
        """
        udd_model.train()   # activate dropout
        shifts = []
        with torch.no_grad():
            for _ in range(self.n_mc):
                ev     = udd_model.infer(pet, clin, cmask, mri, mask=mask)
                pk, _  = self._ds_fuse(udd_model, ev, mask)
                shifts.append(pk - probs_base)
        udd_model.eval()
        return torch.stack(shifts).var(dim=0)   # (B, n_classes)

    # ── feature construction ──────────────────────────────────────────────────

    def _build_I(self, udd_model, pet, clin, cmask, mri, mask_nbr):
        """Build I = [Δ(x), S_var, self_conf, neighbor_conf] for one batch.

        pet and mri must already have the correct values (zeros for inactive
        modality slots according to mask_nbr).

        Returns:
            I      (B, 2*n_classes + 2)  feature tensor
            probs1 (B, n_classes)        prediction WITH neighbour modality
        """
        dev = clin.device
        B   = clin.size(0)

        zero_pet = torch.zeros(B, pet.shape[1],  device=dev)
        zero_mri = torch.zeros(B, mri.shape[1],  device=dev)

        # ŷ⁰ : clinical-only baseline (eval)
        p0, u0 = self._eval_fwd(udd_model, zero_pet, clin, cmask, zero_mri,
                                 _MASK_CLINICAL_ONLY)
        self_conf = (1.0 - u0).squeeze(1)           # (B,)

        # ŷ : with neighbour modality (eval)
        p1, u1 = self._eval_fwd(udd_model, pet, clin, cmask, mri, mask_nbr)
        nbr_conf = (1.0 - u1).squeeze(1)            # (B,)

        delta = p1 - p0                              # (B, n_classes)
        svar  = self._mc_svar(udd_model, pet, clin, cmask, mri, mask_nbr, p0)

        I = torch.cat([delta, svar,
                       self_conf.unsqueeze(1),
                       nbr_conf.unsqueeze(1)], dim=1)   # (B, 2K+2)
        return I, p1

    # ── training ──────────────────────────────────────────────────────────────

    def fit(self, udd_model, train_loader, device, modalities=("mri", "pet")):
        """Collect features from the training fold and fit the SVM.

        Args:
            udd_model:    trained TabularTokenUDD (already in eval mode)
            train_loader: DataLoader for the training fold
            device:       torch device
            modalities:   which neighbour modalities to use as training samples
        """
        all_I, all_p = [], []

        for batch in train_loader:
            pet    = batch["pet_features"].to(device)
            clin   = batch["clinical_features"].to(device)
            cmask  = batch["clinical_missing_mask"].to(device)
            mri    = batch["mri_aseg_features"].to(device)
            labels = batch["label_code"].to(device)

            for mod in modalities:
                mask = MODALITY_MASKS[mod]
                # Provide real features only for active modality slots
                pet_in = pet  if mask[0] else torch.zeros_like(pet)
                mri_in = mri  if mask[2] else torch.zeros_like(mri)

                I, probs1 = self._build_I(udd_model, pet_in, clin, cmask, mri_in, mask)

                preds = probs1.argmax(dim=1)
                p     = (preds == labels).long()    # 1=homogeneous, 0=conflicting

                all_I.append(I.cpu().numpy())
                all_p.append(p.cpu().numpy())

        X = np.vstack(all_I)
        y = np.concatenate(all_p)

        X_scaled = self.scaler.fit_transform(X)
        self.svm.fit(X_scaled, y)
        self.fitted = True

        n_pos  = int(y.sum())
        n_neg  = len(y) - n_pos
        print(f"SVMAuditor fitted — total={len(y)}  "
              f"homogeneous(p=1)={n_pos} ({n_pos/len(y):.1%})  "
              f"conflicting(p=0)={n_neg} ({n_neg/len(y):.1%})")
        return self

    # ── inference ─────────────────────────────────────────────────────────────

    def audit(self, udd_model, pet, clin, cmask, mri, modality, device):
        """Predict audit label for a batch.

        Args:
            modality: 'mri' or 'pet'

        Returns:
            homogeneous: BoolTensor (B,)
                True  → modality is consistent with clinical anchor, use raw features
                False → conflicting, redirect to CVAE for reconstruction
        """
        assert self.fitted, "Call fit() before audit()"
        mask   = MODALITY_MASKS[modality]
        pet_in = pet.to(device) if mask[0] else torch.zeros(pet.shape[0], pet.shape[1], device=device)
        mri_in = mri.to(device) if mask[2] else torch.zeros(mri.shape[0], mri.shape[1], device=device)

        I, _ = self._build_I(udd_model, pet_in, clin.to(device),
                              cmask.to(device), mri_in, mask)
        I_np = self.scaler.transform(I.cpu().numpy())
        p    = self.svm.predict(I_np)
        return torch.from_numpy(p).bool()

    def audit_proba(self, udd_model, pet, clin, cmask, mri, modality, device):
        """Return P(homogeneous) for each sample in the batch."""
        assert self.fitted, "Call fit() before audit_proba()"
        mask   = MODALITY_MASKS[modality]
        pet_in = pet.to(device) if mask[0] else torch.zeros(pet.shape[0], pet.shape[1], device=device)
        mri_in = mri.to(device) if mask[2] else torch.zeros(mri.shape[0], mri.shape[1], device=device)

        I, _ = self._build_I(udd_model, pet_in, clin.to(device),
                              cmask.to(device), mri_in, mask)
        I_np = self.scaler.transform(I.cpu().numpy())
        return self.svm.predict_proba(I_np)[:, 1]   # P(p=1)

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path):
        """Save SVM + scaler to a .pkl file."""
        joblib.dump({
            "svm":       self.svm,
            "scaler":    self.scaler,
            "n_classes": self.n_classes,
            "n_mc":      self.n_mc,
            "fitted":    self.fitted,
        }, path)
        print(f"SVMAuditor saved → {path}")

    @classmethod
    def load(cls, path):
        """Load from a .pkl file."""
        state = joblib.load(path)
        obj   = cls(state["n_classes"], state["n_mc"])
        obj.svm     = state["svm"]
        obj.scaler  = state["scaler"]
        obj.fitted  = state["fitted"]
        return obj
