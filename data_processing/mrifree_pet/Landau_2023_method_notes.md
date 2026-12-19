# Landau et al. (2023): methods reference

Paper: *Quantification of amyloid beta and tau PET without a structural MRI*,
Alzheimer's & Dementia 19:444–455. DOI: 10.1002/alz.12668.

Read from the user-supplied TXT and its companion PDF in
`/home/aiyubali/Downloads/`. These are research notes, not executable methods.
The supporting information was not supplied/read; details absent from the main
paper must be checked before implementing an exact reproduction.

## Pipeline count and scope

- Amyloid: TWO MRI-free ROI approaches (ADNI200 FS and Centiloid/CL), compared
  against ONE MRI-dependent native-space FreeSurfer benchmark: three approaches
  in the comparison, of which two are MRI-free (sections 2.3–2.5; Table 1).
- Tau: TWO MRI-free ROI approaches (ADNI200 FS and CVS35), compared against the
  MRI-dependent benchmark. CVS35 is not an amyloid candidate in this study.
- MRI-free candidates share tracer-specific PET-template normalization into
  MNI-152 space. The study compares ROI definitions, not alternative registration
  algorithms.
- Cross-sectional and longitudinal reference-region variants are not additional
  named MRI-free pipelines. Neither are FBP and FBB tracer variants.

## Data and acquisition

- Amyloid baseline: florbetapir (FBP), N=1290; florbetaben (FBB), N=290.
- Tau baseline: flortaucipir (FTP), N=768.
- Acquisition windows: FBP 50–70 minutes (4 x 5-minute frames); FBB 90–110
  minutes (4 x 5); FTP 75–105 minutes (6 x 5).
- Images were obtained after ADNI/LONI preprocessing. Do not assume raw PET
  images are equivalent inputs without checking the preprocessing specification.
- Longitudinal amyloid comparisons used FBP; FBB was excluded because fewer
  than 100 participants had more than one FBB scan.

## Tracer-specific PET templates (section 2.4.1)

1. For each tracer, select PET scans from 50 Aβ+ impaired, 50 Aβ+ unimpaired,
   50 Aβ− impaired, and 50 Aβ− unimpaired participants (200 scans per template).
2. Normalize the closest MRI to the 1-mm MNI-152 T1 template using SPM12.
3. Apply those transformations to the coregistered PET scans.
4. Average normalized PET scans to generate each tracer's PET template.

For MRI-free quantification, warp each participant's native PET to MNI space
using the appropriate PET template, then sample target/reference masks.
MRI is used in creating the population templates/atlas and in the validation
benchmark; the MRI-free quantification does not require a new participant's MRI.
Do not conflate MRI-assisted template creation with PET-template registration
when applying the MRI-free method.

## Amyloid MRI-free approach 1: ADNI200 FS (section 2.4.3)

- Atlas cohort: 200 randomly selected cognitively normal ADNI participants,
  distinct from the cohort used to define PET templates.
- Generate 112 DK regions from FreeSurfer aparc+aseg segmentations.
- Warp each binary region nonlinearly to template space, smooth, and average
  across 200 MRIs to obtain ROI probability maps. The paper prints the smoothing
  specification as "1.5 mm³ FWHM"; verify its operational interpretation.
- Normalize each probability map to [0,1]; assign each voxel to the region with
  highest probability to build the final atlas.
- Amyloid cortical summary: frontal, temporal, parietal, and cingulate regions.
- Baseline reference: whole cerebellum (GM + WM).
- Longitudinal composite reference: whole cerebellum + brainstem + eroded
  subcortical WM; template-space eroded WM threshold is 0.90.

## Amyloid MRI-free approach 2: Centiloid regions (section 2.4.4)

- Use GAAIN MNI-space Centiloid cortical summary and whole-cerebellum masks.
- Cortical mask was developed from PiB AD-versus-control contrast; Table 1 lists
  frontal, temporal, parietal, precuneus, anterior striatum, and insula.
- Whole-cerebellum mask is truncated below z=−52 mm and above z=−15 mm.
- For longitudinal WM-containing reference, use ADNI200 FS eroded WM because
  there was no CL WM mask. Table 1 describes the ADNI200 FS-defined composite
  reference; section 2.4.4/Table 4 explicitly identify the borrowed WM component.
  Check distributed masks before resolving any construction details in code.
- Using Centiloid ROI masks produces SUVRs first. Conversion to Centiloid units
  is a separate calibrated operation; equations are in supporting information.

## MRI-dependent benchmark (section 2.3)

- FreeSurfer v7.1.1, native-space DK target/reference parcellations.
- Amyloid cortical targets and whole-cerebellum reference parallel the ADNI200
  FS anatomical definitions.
- Longitudinal composite: whole cerebellum + brainstem + eroded subcortical WM.
  Native WM smoothing is printed as "8 mm³", with threshold 0.70; verify the
  precise smoothing implementation before reproducing it.
- MRI closest to baseline PET defines ROIs for all longitudinal visits.

## Amyloid results and thresholds

- CL was the best-performing amyloid MRI-free approach overall (section 3.2).
- Baseline positivity agreement with MRI-dependent classification:
  - CL: FBP 94.3% (kappa .89); FBB 93.1% (.86).
  - ADNI200 FS: FBP 93.6% (.87); FBB 91.4% (.83).
- ADNI200 FS compressed the dynamic range and underestimated high amyloid
  burden more strongly; atrophy-related discrepancy was greater than for CL.
- Longitudinal group-separation Cohen's d, MRI-dependent / ADNI200 FS / CL:
  whole-cerebellum reference .17 / .06 / .12; composite .65 / .34 / .44 (Table 4).
  Thus CL was best among the two MRI-free candidates, while the MRI-dependent
  benchmark retained higher longitudinal effect sizes.
- MRI-dependent positivity thresholds FBP 1.11 and FBB 1.08 were transformed
  into method-specific MRI-free units by regression. Do not apply these native
  thresholds directly to MRI-free SUVRs without calibration.
- Section 3.3 reports MRI-free CL-method equivalents of 27 CL for FBP and 22 CL
  for FBB, versus 20 and 18 CL in the prior MRI-dependent conversion. These are
  pipeline-specific results, not universal clinical thresholds.

## Tau details retained for later work

- Target regions: entorhinal cortex and temporal metaROI (amygdala, entorhinal,
  fusiform, inferior temporal, middle temporal).
- MRI-free ROI choices: ADNI200 FS or FreeSurfer CVS35 MNI-space atlas.
- Reference: inferior cerebellar cortex; eroded subcortical WM also evaluated
  for longitudinal analyses.
- Native inferior cerebellar cortex: intersection of FS cerebellar GM labels
  8/47 with reverse-normalized SUIT regions 6, 8–28, 33, 34.
- ADNI200 FS baseline positivity agreement: entorhinal 90.4%, temporal 92.4%;
  CVS35: 89.1%, 91.1%. Temporal continuous agreement exceeded entorhinal.
- Tau validation is for FTP; generalization to other tau tracers is unproven here.

## Reproduction cautions and unresolved details

- Main paper does not establish all PET-only registration settings (optimizer,
  interpolation, deformation settings, etc.); obtain supporting methods/code.
- Template resolution (1-mm MNI T1 used in construction) does not by itself
  specify every final image/mask grid or resampling setting.
- This comparison did not include partial-volume correction.
- A discussion sentence calls the poorer amyloid comparator "CVS35". This is
  inconsistent with Methods, Table 1, and Results, which specify ADNI200 FS;
  treat it as an apparent editorial error, not a third amyloid MRI-free method.
- The paper discourages directly pooling separately processed MRI-dependent
  and MRI-free SUVRs; process the cohort consistently or calibrate explicitly.
- Before coding, obtain exact distributed PET templates, masks, preprocessing
  specification, supporting methods, and tracer/pipeline conversion equations.

## Implementation assessment for ADNI amyloid PET (2026-10-22)

Recommendation (engineering assessment): begin with the CL-mask MRI-free
approach, one tracer at a time, using cross-sectional whole-cerebellum SUVR as
the first output. Add calibrated Centiloids and longitudinal composite-reference
analysis after registration and sampling have been checked.

Reasons:

- CL uses existing global cortical and whole-cerebellum masks. GAAIN currently
  lists `Centiloid_Std_VOI.zip` and processing/calibration resources. Download
  availability of the exact binary files has not yet been tested.
- ADNI200 FS adds dependence on the exact population atlas. Recreating it is
  considerably more work if it cannot be obtained. If the published atlas is
  available, applying ADNI200 FS is much closer in complexity to applying CL;
  neither application requires FreeSurfer on each new participant.
- CL had better amyloid performance than ADNI200 FS in the supplied paper.
- Both choices still require reliable PET-template registration and visual QC.
  Choosing CL does not remove that shared difficult step.

Proposed first implementation:

1. Inventory tracer, series description, acquisition window, frame count,
   preprocessing/smoothing version, and image IDs; start with FBP/AV45 or FBB.
2. Use a consistent ADNI motion-corrected, averaged, uniform-resolution input
   series. Convert DICOM to NIfTI if needed. Check headers, coverage, orientation,
   and duplicates; do not re-average an already averaged image or add arbitrary
   smoothing to an already harmonized image.
3. Obtain and identify the appropriate published PET template, exact CL target
   and whole-cerebellum masks, and the original normalization specification.
4. Implement batch PET-template normalization and mask/grid matching, retain
   transformations, and create PET/template/mask overlay QC images.
5. Extract mean cortical and whole-cerebellum activity; calculate their ratio.
   Export image IDs, tracer, means, SUVR, QC flags, and processing provenance.
6. Check a small pilot (for example 10–20 scans spanning low/high uptake and
   scan quality); expand validation separately. The pilot size is a practical
   suggestion, not an adequate independent validation study by itself.
7. Where possible, compare with matching ADNI MRI-dependent summaries from
   the same processing generation. Differences are expected across methods;
   table agreement alone does not establish registration quality.
8. Add SUVR-to-CL conversion only after confirming compatibility with the tracer,
   acquisition window, preprocessing, registration, target and reference masks.
   Otherwise perform appropriate independent calibration/validation.

Software assessment: a batch workflow around SPM12 is the preferred starting
point when reproducing the paper. Standalone SPM plus its matching MATLAB
Runtime can run batches without a MATLAB licence; the specific SPM12 build and
required modules must be confirmed. A Python/ANTsPy alternative is implementable,
but changes registration and requires separate validation and calibration checks.
It must not be called an exact Landau reproduction merely because it uses CL
masks. Current shell checks found no MATLAB/Octave/ANTs/FSL/dcm2niix on PATH,
and the active Python lacked common neuroimaging libraries; no installation was
attempted. Other environments/install locations were not exhaustively searched.

Current ADNI documentation states that amyloid/tau PET were retrospectively
reprocessed at 6 mm resolution in 2023, after the earlier 8 mm convention.
Choose the preprocessing generation explicitly and do not silently combine
different versions. This is particularly relevant to reproducing the 2023 paper
and applying historical conversion equations or positivity thresholds.

Verified public references:

- GAAIN masks/calibration resources: https://gaain.org/centiloid-project
- ADNI preprocessing and resolution history:
  https://adni.loni.usc.edu/data-samples/adni-data/neuroimaging/pet/
- Current ADNI numerical-summary documentation:
  https://adni.loni.usc.edu/quick-start-guide-asset/pet.html
- SPM12 software: https://www.fil.ion.ucl.ac.uk/spm/software/spm12/
- Standalone batch execution:
  https://www.fil.ion.ucl.ac.uk/spm/docs/installation/standalone/
- ANTsPy registration capabilities:
  https://antspy.readthedocs.io/en/stable/registration.html

The original Landau tracer-specific template files, atlas files, and supporting
registration settings have not yet been obtained. A newer generic amyloid
template workflow appears in public Berkeley SCAN documentation, but it should
not be silently substituted for the original tracer-specific workflow.

## Working prototype added (2026-10-22)

The user's next instruction authorized developing the pipeline and starting with
one tracer. Implemented a first **AV45/FBP CL-mask variant**, documented in
`README.md` and `docs/ADNI_download_guide_bn.md`, with code in `mrifree_pet/`.

- Downloaded unmodified GAAIN 2-mm CTX and whole-cerebellum masks.
- Original Landau template/settings remain unavailable. For a functioning
  prototype, explicitly used the published rPOP FBP average template and
  Python/ANTsPy affine+SyN registration. This changes the method; it is neither
  an exact Landau reproduction nor a reproduction of rPOP's full pipeline.
- Public GAAIN mask qforms and sforms conflict. The shipped config explicitly
  uses their sforms; masks are mapped in physical space to the template and
  retain their full original volume. Subject PET affine conflicts are rejected.
- Added batch input checks, coverage/Jacobian checks, original-uptake sampling,
  whole-cerebellum SUVR, NIfTI outputs, QC figures, CSV and provenance hashes.
- No conversion equation/positivity cutoff is applied. Centiloid output is empty
  and marked not calibrated. Every processed scan requires visual review.
- A local Python 3.12 environment and official dcm2niix executable are available.
  Earlier environment checks described the original default shell, before this
  environment was created; they are not the current implementation status.
- Technical tests use synthetic data, including actual ANTs registration and
  actual DICOM-to-NIfTI conversion. No participant data have yet been supplied.
- Requested real-data pilot: 10–20 AV45 Step-4 uniform-resolution scans, one
  processing generation (prefer 6 mm), 50–70-minute acquisition, with image IDs,
  search metadata and optional matching Berkeley numerical summaries.

## Latest user direction: original Landau method

The user explicitly selected the original Landau 2023 template/method instead
of the rPOP/ANTs variant. Reproduction is not ready: original FBP binary and
PET-only registration settings remain unverified/unacquired. The earlier
prototype is retained with its own label; no original template filename or
SPM parameters have been invented. Resource inventory is under
`assets/landau2023/`; acquisition instructions and an unsent author-request
draft are under `docs/Landau_2023_original_resources_bn.md` and
`docs/Landau_2023_resource_request_email.txt`.

The publisher lists `alz12668-sup-0001-SuppMat.docx`; its direct download returned
HTTP 403. A related primary publication identifies "UC Berkeley- MRI-free
processing methods" in DOD-ADNI as a methods-document lead, not a verified
location of the original template binary. SPM12 source files were found at
`/home/aiyubali/Downloads/data/spm12`; their presence does not establish an
available MATLAB/standalone runtime or the original authors' PET batch.

## User-approved actual-data preliminary run (22 October 2026)

The user subsequently explicitly approved preliminary actual-PET results using
the existing rPOP template / ANTs variant, with clear non-Landau-reproduction
labelling, and requested removal of old generated synthetic inputs/results.
That approval governs the current active workflow. Faithful original-method
resource acquisition remains future work, not a claim about this run.

768 actual DICOM files were organized into eight per-image folders and converted.
XML verified four acquisition pairs (two participants). Only the four series
explicitly labelled 6 mm entered the quantitative run. Legacy effective FWHM
remains unverified. Injection timing is absent and actual window columns remain
blank; a separately documented nominal protocol is explicitly allowed only in
the current preliminary config. All four processed with no run failures.

Active config: `configs/av45_actual_6mm_preliminary.json`.
Manifest: `manifests/av45_pilot.csv`.
Results: `outputs/av45_actual_6mm_preliminary/`.
Professor presentation: `reports/professor_2026-10-23/`.
