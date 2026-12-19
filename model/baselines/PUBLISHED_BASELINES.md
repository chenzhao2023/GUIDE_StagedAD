# Published-method baselines

Seven of this project's DL baselines are adaptations of a specific published method, rather than
a generic architecture (unlike MLP / ResNet-MLP / FT-Transformer / SNN / TabNet, which are
standard tabular-DL architectures with no missing-modality or uncertainty machinery to adapt).
This document summarizes what each paper actually proposed, and exactly what changed to make it
run on this project's data and fit its evaluation protocol.

All seven share the same starting constraint: this project's PET and MRI inputs are already
ROI-level tabular vectors (PUP / FreeSurfer region statistics), not raw 3D images or cortical
surface meshes. Every paper below assumes raw images (or, in one case, per-scalar clinical
features close enough to this project's own tabular clinical block to need no change). Any
image-specific machinery in a given paper (convolutional encoders/decoders, deformable
sampling, voxel-level contrastive losses, GAN-based image synthesis) has no equivalent in this
project's data and is not implemented. What is reused in every case is the paper's core
*fusion/uncertainty mechanism*, generalized to operate on whole-modality feature vectors
(clinical, MRI, PET) instead of images.

All seven also assume complete modalities at both train and test time. Each paper's own
missing-modality machinery (see each section below) exists specifically to handle a modality
being absent at inference; none of it is implemented, matching every other from-scratch DL
baseline in this project's comparison table.

---

## 1. EDL Referral

**Paper:** Hagos, Curran & Mac Namee, "Reducing inference cost of Alzheimer's disease
identification using an uncertainty-aware ensemble of uni-modal and multi-modal learners,"
*Scientific Reports*, 2025. https://doi.org/10.1038/s41598-025-86110-y
**Code:** `/app/model/EDLReferral/train_edl_referral.py`

**Original idea.** A uni-modal MRI model `f` is trained with Evidential Deep Learning (EDL,
Sensoy et al. 2018): its final layer outputs non-negative "evidence" per class instead of a
softmax, which parameterizes a Dirichlet distribution whose spread gives a direct uncertainty
estimate (not just class probabilities). At inference, `f`'s own uncertainty on a given subject
decides whether an MRI-only prediction is trusted or whether an FDG-PET scan should be acquired
and fed to a separate multi-modal model `h` (MRI+PET, late-fusion concatenation). Two threshold
functions decide the switch: **simple** (a flat cutoff on uncertainty) and **distance-based**
(cosine similarity, in `f`'s penultimate embedding space, between a test subject and the average
embedding of the training set's lowest-uncertainty-correct vs. highest-uncertainty subjects). The
paper reports up to 92% fewer PET scans with no loss of accuracy.

**What changed for this project's data.**
- The published repo (`github.com/Msgun/uncertainty-based-multimodality`) turned out to be
  non-runnable notebook fragments: undefined globals, a hardcoded `num_classes=2`, TensorFlow/
  Keras against this project's PyTorch stack, and CNN branches for 3D-SSP PET images and raw MRI
  volumes this project has no equivalent of. This is therefore a from-scratch reimplementation of
  the *method* described in the paper's prose and equations, not a port of the repo's code.
- The paper's uni-modal/multi-modal roles (MRI-only `f` / MRI+PET `h`) are remapped onto this
  project's own anchor structure: `f` is **clinical-only** (this project's cheap anchor, not
  MRI), and `h` is **clinical+MRI+PET** late fusion (one single escalation, not this project's
  own two-stage clinical→+MRI→+PET cascade; kept faithful to the paper's single-switch design
  rather than smuggling in this project's own gate under a different name).
- The EDL loss (`edl_digamma_loss`, KL-to-uniform regularizer) was ported from TensorFlow to
  PyTorch and generalized from the paper's hardcoded 2 classes to however many classes each task
  has (2 or 3 here).
- Final class predictions are read off `argmax(raw evidence logits)`, not `argmax(alpha/S)` (the
  Dirichlet's expected probability): whenever a sample's evidence is 0 for every class (common
  with EDL's ReLU evidence head on an imperfectly-trained model), `alpha/S` is uniform across
  classes and its argmax silently collapses to class 0. This was a real bug found and fixed
  during development, not a design choice; see the script's own docstring for the accuracy
  impact (30+ points on affected folds).
- The reported operating point uses a **rank-based** cheap/expensive split
  (`rank_based_cheap_mask`): the cheapest `keep_cheap_quantile` fraction of each split, by rank
  within that split's own uncertainty distribution, is answered from `f` alone; everyone else
  escalates to `h`. This replaced an earlier attempt at transferring a fixed uncertainty
  *value* from validation to test, which was unstable whenever `f`'s uncertainty output was
  narrowly banded (observed directly: one fold's escalation rate swung from 93% to 45% between
  two threshold-grid points 0.05 apart).

---

## 2. 3MT (Cascaded Multi-Modal Mixing Transformer)

**Paper:** Liu, Liu, Zhang, To, Nasrallah & Chandra, "Cascaded Multi-Modal Mixing Transformers
for Alzheimer's Disease Classification with Incomplete Data," *NeuroImage*, 2023.
https://doi.org/10.1016/j.neuroimage.2023.120267
**Code:** `/app/model/ThreeMT/train_three_mt.py`

**Original idea.** A learned latent query vector is refined by a sequence of Cascaded Modality
Transformers (CMTs), one per modality (age, gender, MMSE, 3D MRI, ...): each CMT runs
self-attention on the running query, then cross-attention injecting that modality's own
embedding, then an MLP block, all residual. Different modalities get different embedding
schemes: categorical (a lookup table, for e.g. gender), ordinal (a linear layer, for e.g. age
or MMSE), and image (a CNN-transformer encoder, for 3D MRI). A **Modality Dropout (MDrop)**
module randomly zeroes modality embeddings during training to simulate missing-data scenarios,
and an auxiliary classifier is attached after every CMT (inspired by GoogLeNet's auxiliary
heads) so gradient signal reaches early modalities in the cascade even though only the final
CMT's output is used at inference. The paper reports state-of-the-art AD-vs-CN accuracy and
strong robustness to missing modalities on both ADNI and an external AIBL evaluation.

**What changed for this project's data.**
- The paper's clinical scalars already use exactly this project's kind of tabular embedding
  (categorical/ordinal, i.e. a linear layer per scalar); only the 3D MRI modality needed
  image-specific machinery (the CNN-transformer encoder in the paper's Fig. 2), which was
  dropped since this project's MRI is already an ROI-tabular vector.
- Each of this project's three modalities (clinical, MRI, PET) is embedded as **one** token
  (`LayerNorm → Linear` to the shared transformer width) rather than the paper's
  one-embedding-per-scalar-feature scheme, since the ROI vectors are already dense feature
  blocks, not individually-meaningful scalars the way age or MMSE are.
- CMT injection order is clinical → MRI → PET, matching this project's own cheap-anchor-then-
  neighbor convention (the paper has no fixed order requirement; it is dataset/task specific).
- **MDrop and the per-CMT auxiliary outputs are not implemented**: both exist specifically for
  missing-modality robustness, which is out of scope here (see this document's intro). What is
  kept is the CMT cascade itself: the paper's own ablation (Table 6) shows this mechanism, not
  MDrop or the auxiliary heads, is what drives most of its accuracy gain over a plain
  concatenation baseline.

---

## 3. DSIP-SPDN

**Paper:** Xu, Wang, Feng, Zhang & Ning, "Domain-specific information preservation for
Alzheimer's disease diagnosis with incomplete multi-modality neuroimages," *Medical Image
Analysis*, 2025. https://doi.org/10.1016/j.media.2024.103448
**Code:** `/app/model/DSIPSPDN/train_dsip_spdn.py`

**Original idea.** The full DSIP framework is two stages. **SIGAN** (a specificity-induced GAN)
imputes a missing MRI or PET image: two reconstruction paths preserve modality-specific detail
via error-aware pooling (EAP, an irregular-receptive-field downsampling operator) and
context-aware attention (CAA, an upsampling operator using query/key/value semantic matching),
and a modality style transfer (MST) module bridges the style gap between MRI and PET features
via stacked ADAIN layers before decoding. **SPDN** (specificity-promoted diagnosis network) then
does the actual diagnosis from complete-modality features: a cross-modality enhancement (CME)
module builds one shared kernel from both modalities' features and convolves it back into each,
so each modality's enhanced representation carries some of the other modality's information
without losing its own specificity; a **dual-head classifier** per modality has a main head
(predicts its own modality's label) and an auxiliary head (predicts the *other* modality's
label from its own features), with the auxiliary head's output pulled via KL divergence toward
the corresponding main prediction, deliberately never tying the two main heads directly
together, so a weak modality cannot drag a strong one down through a forced consistency
constraint.

**What changed for this project's data.**
- SIGAN's entire apparatus (EAP, CAA, MST/ADAIN, GAN discriminators, voxel-level reconstruction
  losses) operates on raw 3D image volumes and has no equivalent on ROI-tabular data: there are
  no images to generate. **Only SPDN is implemented**; SIGAN's missing-modality imputation stage
  is skipped entirely (see this document's intro), which is also why this baseline assumes
  complete modalities.
- SPDN itself is generalized from the paper's 2 modalities (MRI, PET) to this project's 3
  (clinical, MRI, PET): CME's convolution kernel becomes an MLP-produced gating vector applied
  multiplicatively to each modality's MLP-encoded feature (`Z_m * gate + Z_m`), and the
  dual-head design becomes one auxiliary head **shared across all three modalities** (applied to
  each modality's enhanced feature and pulled via KL divergence toward that same modality's own
  main prediction) rather than the paper's pairwise cross-modality auxiliary heads, since a
  fully pairwise scheme across 3 modalities has no direct 2-modality analogue to generalize from.
- The paper never needs a single combined prediction (it evaluates each modality's own main
  head against ground truth separately); this baseline reports the plain average of the three
  modalities' main-head probabilities, matching the single blended prediction every other
  baseline in this project's comparison reports.

---

## 4. MDSFD-DI (Modality Disentanglement and Specific Features Distillation)

**Paper:** Jia, Zhang & Jia, "MDSFD-Net: Alzheimer's disease diagnosis with missing modality via
disentanglement learning and feature distillation," *Neural Networks*, 2026.
https://doi.org/10.1016/j.neunet.2025.108128
**Code:** `/app/model/MDSFDNet/train_mdsfd.py`

**Original idea.** The full MDSFD-Net has two modules. The **disentanglement-based imputation
(DI) module** splits each modality's features into a modality-shared part and a
modality-specific part: a single shared encoder (one set of weights, applied to every modality)
produces the shared features, pulled together across modalities by a **shared constraint
objective** (MSE between modalities' shared features); separate modality-specific encoders
produce the specific features, pulled apart via a **spatial-channel modality disentanglement
(SCMD)** contrastive loss, defined per-voxel in both the spatial and channel dimensions of a 3D
feature map (same-modality-different-position pulled together, different-modality-same-position
pushed apart). When a modality is missing, its shared features are imputed directly from the
available modality's shared features. The **specific features distillation (SFD) module** then
transfers modality-specific information from a complete-modality "teacher" branch to an
incomplete-modality "student" branch via a regularized knowledge distillation (R-KD) mechanism,
which down-weights the transfer whenever the teacher's own prediction is less confident than the
student's, to avoid propagating the teacher's mistakes.

**What changed for this project's data.**
- SFD exists purely to handle missing modalities at test time and is not implemented (see this
  document's intro); this baseline uses only the DI module's disentanglement idea, generalized
  to 3 modalities (clinical, MRI, PET) from the paper's 2 (MRI, PET).
- SCMD's contrastive loss is defined over voxel spatial position and channel index in a 3D
  feature map, and this project's ROI-tabular vectors have neither: each modality is one flat
  vector with no spatial or channel structure to exploit. This is simplified to the
  modality-level equivalent of the same underlying goal (modality-specific features should
  differ across modalities): the mean pairwise **cosine similarity** between every pair of
  modalities' specific feature vectors, pushed toward zero, replacing the paper's per-voxel
  positive/negative sampling.
- The shared encoder is made genuinely shareable across modalities of different raw
  dimensionality by giving each modality its own linear input projection to a common width
  before the shared encoder runs; the paper's modalities (MRI, PET) are both images and already
  share a common input shape, so this projection step has no counterpart in the original design.
- With all three modalities always present, the paper's missing-modality self-attention fusion
  step (used only when a modality's shared features are imputed) reduces to concatenation:
  shared and specific features from all three modalities are concatenated directly and fed to a
  classification head, with no self-attention fusion implemented.

---

## 5. mmFormer

**Paper:** Zhang, He, Yang, Li, Wei, Huang, Zhang, He & Zheng, "mmFormer: Multimodal medical
transformer for incomplete multimodal learning of brain tumor segmentation," *MICCAI*, 2022,
pp. 107-117. One of the comparison baselines in MDSFD-Net (section 4 above).
**Code:** `/app/model/MMFormer/train_mmformer.py`

**Original idea.** Each modality gets a hybrid encoder (a CNN, then an intra-modal transformer
over that modality's own tokens); an inter-modal transformer then runs over the concatenation of
every modality's tokens; a convolutional decoder produces the segmentation. Auxiliary
regularizers (a separate decoder per modality, trained on that modality's features alone) and
random modality dropout during training make the model robust to missing inputs.

**What changed for this project's data.**
- Each modality's CNN stage becomes a dense tokenizer (`LayerNorm → Linear → reshape` into 8
  tokens), followed by the intra-modal transformer over those tokens; the inter-modal transformer
  and the two-level (intra, then inter) structure are kept.
- The segmentation decoder becomes a classification head on the pooled inter-modal output, and
  the per-modality auxiliary decoders become per-modality auxiliary classification heads, their
  loss added at weight 0.5.
- **Modality dropout is not implemented** (see this document's intro).

---

## 6. Mix-Transformer (middle fusion)

**Paper:** Duong, Tran & Gahm, "Multimodal surface-based transformer model for early diagnosis
of Alzheimer's disease," *Scientific Reports*, 2025. https://doi.org/10.1038/s41598-025-90115-y
**Code:** `/app/model/MixTransformer/train_mix_transformer.py`

**Original idea.** Cortical-surface features (FreeSurfer thickness, sulcal depth and curvature
from MRI; PETSurfer SUVR from each PET tracer) are resampled onto an icosphere and cut into 640
triangular patches per modality stream. Each stream runs through 3 self-attention transformer
blocks, then through 3 "mix-transformer" blocks in which it cross-attends to the other stream
(query from its own stream, key/value from the other). The streams' outputs are flattened,
concatenated and classified. The paper shows this middle fusion beating early and late fusion.

**What changed for this project's data.**
- There are no cortical-surface meshes here, so the icosphere patches become a dense tokenizer
  per modality (8 tokens each). This is the input change that excluded this paper the first
  time; only the fusion architecture is reused.
- The paper has two streams (MRI, PET); here there are three (clinical, MRI, PET), and each
  stream's cross-attention takes its key/value from the concatenation of the other two streams.
- The paper's own defaults are kept: 3 + 3 blocks, 3 heads, hidden dim 192, dropout 0.1, Adam with
  a one-cycle cosine schedule from 1e-3 to 1e-5, and Gaussian noise injected into the inputs
  during training.

---

## 7. FCN+MLP fusion (Qiu et al.)

**Paper:** Qiu, Joshi, Miller, Xue, Zhou, Karjadi, Chang, Joshi, Dwyer, Zhu *et al.*,
"Development and validation of an interpretable deep learning framework for Alzheimer's disease
classification," *Brain* 143(6), 1920-1933, 2020. A comparison baseline in 3MT (section 2 above).
**Code:** `/app/model/QiuFusion/train_qiu_fusion.py`

**Original idea.** Two stages. A fully convolutional network, trained on MRI patches, turns each
subject's MRI into a disease probability map, whose values at high-risk locations become that
subject's imaging features. An MLP then combines those MRI-derived features with non-imaging
variables (age, gender, MMSE) to produce the final diagnosis.

**What changed for this project's data.**
- There is no raw MRI to run an FCN over, so stage 1 is one small MLP classifier per imaging
  modality (MRI and PET; the paper had only MRI), and its class-probability output stands in for
  the disease-probability features.
- Stage 2 is an MLP on [MRI-stage probabilities, PET-stage probabilities, the full clinical
  block], rather than the paper's three clinical variables.
- The stage-1 outputs fed to stage 2 for the training rows come from 5-fold cross-fitting inside
  the training split, so stage 2 never learns from stage-1 predictions on rows stage 1 was fitted
  to. Validation and test rows get predictions from a stage-1 model fitted on the whole training
  split. This is standard stacking practice and a deliberate addition; the paper does not
  describe cross-fitting.

---

## Summary table

| Model | Paper's core mechanism kept | Paper's missing-modality machinery (not implemented) |
|---|---|---|
| EDL Referral | EDL uncertainty gating a uni-modal → multi-modal escalation | N/A: the escalation *is* the method; only the threshold-selection convention changed |
| 3MT | Cascaded cross-attention modality injection (CMT) | Modality Dropout (MDrop), per-CMT auxiliary outputs |
| DSIP-SPDN | Cross-modality enhancement (CME) gate + dual-head classifier | SIGAN (GAN-based image imputation, EAP/CAA/MST) |
| MDSFD-DI | Shared-vs-specific feature disentanglement | Specific Features Distillation (SFD / R-KD) |
| mmFormer | Intra-modal then inter-modal transformers, per-modality auxiliary heads | Random modality dropout |
| Mix-Transformer | Per-stream self-attention, then cross-attention between streams (middle fusion) | N/A: the paper does not handle missing modalities |
| FCN+MLP fusion (Qiu et al.) | Two-stage: imaging-only networks produce disease-probability features, an MLP fuses them with clinical data | N/A: the paper does not handle missing modalities |
