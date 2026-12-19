# OASIS-3 raw imaging download

Downloads **raw** amyloid PET and **raw** T1w MRI from OASIS-3, paired 1:1 by
acquisition time, plus the clinical tables.

> **Running it?** [`PIPELINE.md`](PIPELINE.md) is the runbook. This file is the
> background: what each file is, how the cohort was built, and why.

Nothing here uses OASIS's own derivatives — no PUP SUVR output, no FreeSurfer
output. FreeSurfer and PUP are run separately on the raw data, so every subject
goes through one consistent software version.

| Requirement | Source |
|---|---|
| clinical variables | `probe_clinical.py` → NACC UDS forms, psychometrics, demographics |
| T1-weighted structural MRI | `download_raw.py` → `*_T1w.nii.gz`, unprocessed |
| amyloid PET | `download_raw.py` → `*_pet.nii.gz`, reconstructed dynamic, pre-PUP |

---

## Layout

```
<root>/
├── README.md
├── PIPELINE.md
├── scripts/
│   ├── build_cohort.py        pair PET with MRI            (offline)
│   ├── download_raw.py        download the imaging         (network)
│   ├── probe_clinical.py      inspect / download clinical  (network)
│   └── verify_download.py     integrity check              (offline)
├── lists/                     INPUT
│   ├── pet_sessions.csv       every PET session on OASIS-3
│   ├── mr_sessions.csv        every MR session on OASIS-3
│   ├── exclude_pet.txt        PET you choose to drop
│   └── exclude_mr.txt         MR known to have no T1w
├── log/                       created on first run
│   ├── <script>.log           one per script, appended across runs
│   ├── failed_raw.txt         download_raw.py → build_cohort.py
│   └── verify_problems.txt    verify_download.py → build_cohort.py
└── <download dir>/            OUTPUT, set by --out
    ├── cohort/
    │   ├── pairs.csv          the cohort, one row per (PET, MRI) pair
    │   ├── dropped.csv        excluded sessions with reasons
    │   └── rule.md            rules, counts, gap distribution
    ├── pet/<PET_ID>/          *_pet.nii.gz  *_pet.json  *_pet.tsv
    ├── mri/<MR_ID>/           *_T1w.nii.gz  *_T1w.json
    ├── clinical/<scan>/       clinical tables
    └── lists/                 index_raw_pet.csv  index_raw_mri.csv
```

`scripts/` finds `lists/` automatically: `<root>/oasis_dl/lists` first, then
`<root>/lists`. Override with `--lists DIR`.

---

## The four scripts

### `build_cohort.py` — offline

Pairs each amyloid PET with the nearest MR session of the same subject and
writes `cohort/`. One MRI may serve several PET sessions; each PET gets exactly
one MRI. Ties go to the earlier MR date, so the output is reproducible.

Exclusions come from four sources, unioned:

| Source | Written by |
|---|---|
| `lists/exclude_pet.txt` | you |
| `lists/exclude_mr.txt` | you |
| `log/failed_raw.txt` | `download_raw.py`, rows meaning "no T1w" |
| `log/verify_problems.txt` | `verify_download.py`, rows marked `PERMANENT` |

The last two close the loop without hand-curation. `--no-auto-exclude` ignores
them.

### `download_raw.py` — network

Fetches exactly what `pairs.csv` lists; applies no filtering of its own.
Streams to `.part` and renames on completion, so an interrupted transfer never
leaves a truncated file posing as a good one. Each finished directory gets a
`.done` marker, which makes re-runs skip it.

Concurrency is limited by latency, not bandwidth — a single NITRC request can
take 80 seconds. 4–8 threads is the useful range; above 8 risks rate limiting.

### `verify_download.py` — offline

Checks the download against the cohort and opens every NIfTI header. Separates:

| Verdict | Meaning | Handling |
|---|---|---|
| `TRANSIENT` | file missing, truncated, unreadable | `--fix` clears `.done`, re-download |
| `PERMANENT` | the data itself is wrong | `--prune` drops the pair; `build_cohort.py` would too |

`--prune` rewrites `pairs.csv` without the failing pairs, appends them to
`dropped.csv` with the reason, and keeps `pairs.csv.bak`.

### `probe_clinical.py` — network

OASIS-3 keeps its tables inside two pseudo MR sessions, each table type exposed
as a "scan". It downloads them to `$D/clinical/<scan>/`; what each one holds and
how they are turned into one table per PET-MRI pair is in **Clinical data**
below.

---

## Clinical data

### How

```bash
cd /app/data/oasis_data/scripts
python3 probe_clinical.py $NITRC_USER --get --threads 2 --out $D/clinical \
  --only dictionaries,demo,UDSa1,UDSb4,UDSb5,UDSb6,UDSd1,pychometrics     # download (PIPELINE step 6)
python3 build_clinical.py                                                    # one row per pair
```

`build_clinical.py` runs offline and follows the current `cohort/pairs.csv`, so
re-run it whenever the cohort changes. It writes:

| File | Content |
|---|---|
| `cohort/clinical.csv` | one row per pair of `pairs.csv`, same order, keyed by `pet_id` / `mr_id` / `subject`; the label `DIAGNOSIS` (CN / MCI / AD); every usable clinical variable, prefixed by its source (`demo_`, `a1_`, `cdr_`, `npiq_`, `gds_`, `dx_`, `psy_`) |
| `cohort/clinical_columns.csv` | one row per column: source table and column, meaning, codes turned into missing, % missing, `leak` flag |

- **Visit matching.** Every table except `demo` has one row per clinical
  visit (`days_to_visit` from entry, like the imaging). Each pair takes, per
  table, the visit nearest to its MRI date, the same anchor as the diagnosis
  label; `<prefix>_days_from_mri` records how far that visit was. A visit more
  than 365 days away counts as no visit (`--window` changes it).
- **Missing values** are empty cells (NaN in pandas), the usual convention for
  deep-learning inputs that are imputed or masked later; no `-1` or `0`
  stand-ins. NACC/UDS sentinel codes become missing: `9` Unknown / did not
  answer, `8` Unknown / not assessed (UDSd1 biomarker and imaging items), APOE
  `0`, and the neuropsychological "could not complete" codes `88`, `95`-`98`
  when they lie outside the test's range. Real scores that happen to be 88 or
  95-99 (Trail Making seconds, Digit Symbol) are kept: their frequencies show no
  spike at those values.
- Columns that are empty or constant in the cohort are dropped; text duplicates
  of coded columns (`dx1`-`dx5`, `race`) and `AgeatDeath` (future information)
  are left out. Added: `demo_age_at_mri`, `demo_age_at_pet`, `demo_apoe4_count`.
- **Label leakage.** `dx_*` is the clinical diagnosis itself and the CDR
  (`cdr_*`) is part of its criteria: `leak=label` in `clinical_columns.csv`,
  never use them as inputs to predict CN/MCI/AD. MMSE and the neuropsychological
  tests also inform the diagnosis (`leak=partial`).

### Source files (`$D/clinical/`)

| File | What it is | Rows |
|---|---|---|
| `dictionaries/OASIS3_Clinical and Psychometrics_dictionary.xlsx` | data dictionary for every table below: question text and value codes. `OASIS-3_Imaging_Data_Dictionary_v2.0.pdf` covers imaging; `uds2/uds3-ivp-ded.pdf` are the NACC UDS form definitions | - |
| `demo/OASIS3_demographics.csv` | one row per subject: age at entry, sex, education, socioeconomic status, race/ethnicity, handedness, APOE genotype, parents' dementia | 1378 subjects |
| `UDSa1/OASIS3_UDSa1_participant_demo.csv` | UDS form A1, participant demographics per visit: reason for coming, referral, living situation, independence, residence, marital status | 8499 visits |
| `UDSb4/OASIS3_UDSb4_cdr.csv` | UDS form B4, Clinical Dementia Rating: six CDR boxes, sum of boxes, global CDR, **MMSE**, and the clinician diagnoses `dx1`-`dx5` (code and text) | 8626 visits |
| `UDSb5/OASIS3_UDSb5_npiq.csv` | UDS form B5, Neuropsychiatric Inventory Questionnaire: 12 behavioural symptoms (delusions, hallucinations, agitation, depression, anxiety, apathy, ...) present or not, and severity | 8499 visits |
| `UDSb6/OASIS3_UDSb6_gds.csv` | UDS form B6, 15-item Geriatric Depression Scale: each item and the total | 8499 visits |
| `UDSd1/OASIS3_UDSd1_diagnoses.csv` | UDS form D1, **clinical diagnosis**: normal cognition, dementia, MCI subtypes, and each possible cause (AD, Lewy body, vascular, FTD, ...) present / primary / contributing. Source of the CN/MCI/AD label | 8499 visits |
| `pychometrics/OASIS3_UDSc1_cognitive_assessments.csv` | UDS form C1 neuropsychological battery: memory (Logical Memory, Craft Story, Selective Reminding), attention (Digit/Number Span), executive (Trail Making A/B), language (Boston Naming, MINT, verbal fluency), MoCA | 7924 visits |

Clinical timestamps are `d####` days from entry like the imaging, but do not
line up exactly with the scans (a CDR at `d0120`, a PET at `d0423`); that is
what the visit matching above handles.

---

## Input files

### `lists/pet_sessions.csv`, `lists/mr_sessions.csv`

One row per XNAT experiment, exported from the REST API:

| Column | Meaning |
|---|---|
| `label` | session name, e.g. `OAS3XXXX_MR_d0129` |
| `ID` | XNAT accession, e.g. `CENTRAL_E09253` |

These are **not** download lists — they are the full OASIS-3 inventory. Their
job is translating a label into an accession ID, because the REST API only
accepts accession IDs. The download list is `cohort/pairs.csv`.

```
pet_sessions.csv   2154 rows   PiB 1248 + AV45 779 + FDG 127
mr_sessions.csv    2844 rows
```

To regenerate:

```
GET https://www.nitrc.org/ir/data/projects/OASIS3/experiments?xsiType=xnat:petSessionData&format=csv
GET https://www.nitrc.org/ir/data/projects/OASIS3/experiments?xsiType=xnat:mrSessionData&format=csv
```

### `cohort/pairs.csv`

| Column | Meaning |
|---|---|
| `pet_id` / `pet_acc` | PET session label and accession |
| `subject` | subject ID |
| `tracer` | `PIB` or `AV45` |
| `pet_day` | days from study entry — OASIS de-identifies real dates this way |
| `mr_id` / `mr_acc` / `mr_day` | the paired MR session |
| `gap_days` | `abs(pet_day - mr_day)` — **the main QC field** |
| `n_mr_subject` | how many MR sessions this subject has in total |
| `n_mr_within_90d` | how many of them fall within 90 days of this PET |

---

## The cohort as built

```
2027  amyloid PET sessions on OASIS-3   (PiB 1247 + AV45 778; FDG excluded)
 -20  image / frame-timing mismatch
  -2  subject has no MR session at all
  -1  MRI missing its sidecar
----
2004  pairs    1052 subjects    1925 MR sessions
```

`2004 - 1925 = 79` because one MRI can serve several PET sessions — usually PiB
and AV45 acquired around one visit with a single MRI in between.

### Pairs by gap window

| Window | Pairs | Subjects |
|---|---|---|
| ≤ 30 d | ~1638 | ~942 |
| ≤ 90 d | ~1788 | ~991 |
| ≤ 120 d | ~1824 | ~1007 |
| ≤ 180 d | ~1882 | ~1024 |
| no limit | 2004 | 1052 |

Median gap is 0 days at every window — 68% of PET scans were acquired the same
day as their MRI. AV45 barely changes across windows; the long tail is almost
entirely early PiB scans. ≤ 90 d is the conventional threshold for PVC / ROI
analysis and needs no justification in a paper. Exact numbers for your build are
in `cohort/rule.md`.

### Disk

Measured medians: AV45 193 MB, PiB 107 MB, MRI 15 MB per session.

| | Count | Total |
|---|---|---|
| PET | 2004 | ~275 GB |
| MRI | 1925 | ~28 GB |
| clinical | — | < 1 GB |
| | | **≈ 302 GB** |

---

## Design notes

**Pairing uses acquisition time, not PUP's records.** OASIS's PUP output names
the MRI it used, but PUP only ran on 1843 of the 2027 amyloid PET sessions.
Pairing by time recovers the other 184 — about +180 pairs and +70 subjects at
every window. The two approaches produce nearly identical gap distributions
(median 0 d both ways, 90th percentile 100 vs 101 days) and disagree on 49
pairs, so this adds data without lowering pairing quality.

**Filtering is separated from downloading.** `build_cohort.py` decides what is
in; `download_raw.py` only fetches. To change the cohort, re-run
`build_cohort.py` — the download script needs no edits.

**All T1w runs are kept.** OASIS often acquires two runs of the same MPRAGE
protocol in one session — verified identical parameters, about 9 minutes apart.
Both go to `recon-all` as separate `-i` flags; it motion-corrects and averages
them, which is what the repeat acquisition was for. Two runs are **one** MRI and
produce **one** FreeSurfer output.

**Name FreeSurfer subjects by `mr_id`.** One MRI serves several PET sessions, so
keying on `mr_id` means 1925 recon-all runs instead of 2004, and makes
`pairs.csv` usable as the lookup table from PET to FreeSurfer output.

---

## Known data gaps

### 20 PET sessions: image and frame-timing table disagree

Not corruption — this is how OASIS-3 published them. PUP cannot model a PET
whose `*_pet.tsv` does not describe its frames: `nih_4dfp` checks the frame
count against `matrix size [4]` and exits -2 on a mismatch.

| Pattern | Count | Example |
|---|---|---|
| 3D image, shape not divisible by the declared frame count | 9 | `(256,256,127)` with 26 frames declared; `(128,128,2832)` with 26 |
| degenerate `.tsv`: one placeholder frame of 1 s | 6 | 52 volumes, 1 frame declared |
| fewer volumes than frames (image summed, table not updated) | 4 | 4 volumes, 26 frames declared |
| frames stacked along the third dimension | 1 | `2592 = 108 slices x 24 frames` |

The `.tsv` format is a header plus one row per frame:

```
Frame_Start  Frame_mid_time  Frame_duration  Decay_correction_factor  Frame_index
0.000000     7.500000        15.000000       1.000790                 1
```

The degenerate ones carry a single row of `0.0 / 0.5 / 1.0 / 1.0 / 1` — the
image is a normal dynamic series, the timing is simply missing.

`verify_download.py` finds all of these by comparing the NIfTI shape with the
row count of the `.tsv`.

### 7 MR sessions have no T1w scan

Only T2star, FLAIR, dwi and similar. Not knowable offline — the session
inventories do not record which scans a session contains — so it surfaces during
download as `FAIL mri <id> no T1w scan (present: FLAIR)`. `build_cohort.py`
picks them up from `log/failed_raw.txt` on its next run and re-pairs their PET
to the next-nearest MRI, which keeps all 7 PET sessions. Five of them land on an
MRI 860–1121 days away, so a 90-day window drops those anyway.

### 2 PET sessions have no MRI at all

`OAS3XXXX_AV45_d4779` and `OAS3XXXX_PIB_d0149` — those subjects have no
published MR session. Listed in `dropped.csv`.

### Other

- **25 pairs have a gap over one year**, up to 4170 days. Filter on `gap_days`.
- **FDG PET (127 sessions) is excluded** — not an amyloid tracer.
- **Tau PET (AV1451) is excluded** — out of scope.
