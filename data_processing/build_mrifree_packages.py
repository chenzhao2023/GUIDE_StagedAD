"""Build model-ready packages from the MRI-free PET data (data/processed_data).

One package per cohort (ADNI, AIBL, NACC, OASIS-3), two variants each:
    data/mrifree_pet_packages/<cohort>/            PET = regional SUVR + tracer one-hot
    data/mrifree_pet_packages/<cohort>_notracer/   PET = regional SUVR only

Each package holds
    samples.csv           one row per PET scan: subject, visit, DIAGNOSIS, clinical, MRI and PET features
    feature_columns.json  which columns are clinical / MRI / PET features (read by dataloader dataset="table")
    dropped_columns.json  every removed column with the reason (summarised in data/mrifree_pet_packages/README.md)

ADNI merges the four phases ADNIGO, ADNI2, ADNI3 and ADNI4 into one cohort (subject = PTID, so a
subject seen in several phases stays in one split). Its clinical data arrived later (2026-12-09).
Missing values stay NaN here; the dataloader fills them after standardisation (train-fold mean).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

SRC = P.PROCESSED
OUT = P.PACKAGES

LABEL_MAP = {"CN": "CN", "HC": "CN", "MCI": "MCI", "AD": "AD"}


def rd(p):
    return pd.read_csv(p, low_memory=False)


# ----------------------------------------------------------------------------- PET
def pet_features(cohort_dir):
    """Keep the regional *_SUVR columns that are shared by every cohort and not all-NaN."""
    dirs = [cohort_dir] if isinstance(cohort_dir, str) else cohort_dir
    pet = pd.concat([rd(SRC / "PET" / d / "measurements.csv") for d in dirs], join="inner",
                    ignore_index=True)
    dropped = {}
    bad = pet["regional_status"].isin(["failed", "not_quantified"])
    suvr = [c for c in pet.columns if c.endswith("_SUVR")]
    allnan = [c for c in suvr if pet.loc[~bad, c].isna().all()]
    # SUVR columns that exist for only a minority of scans (e.g. ADNI COMPOSITE_REF_SUVR, 96% empty)
    mostly_empty = [c for c in suvr if c not in allnan and pet.loc[~bad, c].isna().mean() > 0.5]
    keep = [c for c in suvr if c not in allnan and c not in mostly_empty]
    # scans with no regional SUVR at all (ADNI2/3 "research_ratio_needs_visual_review": only a
    # research ratio was computed) carry no PET information and are removed like failed scans
    bad = bad | pet[keep].isna().all(axis=1)
    for c in pet.columns:
        if c in keep or c in ("image_id", "tracer"):
            continue
        if c in allnan:
            dropped[c] = "PET: SUVR column empty for every scan"
        elif c in mostly_empty:
            dropped[c] = "PET: SUVR column empty for more than half of the scans"
        elif c.endswith("_ATLAS_VOLUME_MM3"):
            dropped[c] = "PET: template atlas volume, identical for every scan (MRI-free pipeline)"
        elif c.startswith(("PARTIAL_", "RESEARCH_")):
            dropped[c] = "PET: cohort-specific coverage/research ratio, not present in every cohort"
        elif c in ("subject_id", "session_id", "scan_date"):
            dropped[c] = "PET: identifier/date"
        else:
            dropped[c] = "PET: processing metadata/QC field, not a feature"
    dropped["image_id"] = "PET: identifier (used for joining)"
    dropped["tracer"] = "PET: tracer name (encoded as TRACER_* one-hot in the tracer variant)"
    n_bad = int(bad.sum())
    pet = pet.loc[~bad, ["image_id", "tracer"] + keep].copy()
    pet["tracer"] = pet["tracer"].replace({"AV45": "FBP"})
    return pet, keep, dropped, n_bad


# ----------------------------------------------------------------------------- MRI
def mri_features(cohort_dir):
    dirs = [cohort_dir] if isinstance(cohort_dir, str) else cohort_dir
    mri = pd.concat([rd(SRC / "MRI" / d / "mri_features.csv") for d in dirs], join="inner",
                    ignore_index=True)
    dropped = {"dataset": "MRI: constant cohort name", "image_id": "MRI: identifier (used for joining)"}
    for c in mri.columns:
        if c.endswith("_Index"):
            dropped[c] = "MRI: row index of the ROI in aseg.stats, identical for every scan"
        elif c.endswith("_SegId"):
            dropped[c] = "MRI: FreeSurfer segmentation ID, identical for every scan"
    keep = [c for c in mri.columns if c not in dropped]
    const = [c for c in keep if mri[c].nunique(dropna=True) <= 1]
    for c in const:
        dropped[c] = "MRI: constant across scans"
    keep = [c for c in keep if c not in const]
    mri = mri[["image_id"] + keep].drop_duplicates("image_id")
    return mri, keep, dropped


# ----------------------------------------------------------------------------- clinical helpers
def uds_missing_to_nan(df, cols):
    """NACC/OASIS UDS codes: 8/9 (not assessed/unknown) on small categorical scales,
    88/99 on two-digit codes, and 88.8/888/777/999/8888/9999 on continuous fields."""
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        obs = v.dropna()
        if obs.empty:
            continue
        for s in (-4, -1):
            v = v.mask(v == s)
        for s in (88.8, 888, 888.8, 777, 999, 8888, 9999):
            v = v.mask(v == s)
        rest = obs[~obs.isin([8, 9, 88, 99])]
        if not rest.empty and rest.max() <= 7:
            v = v.mask(v.isin([8, 9]))
        if not rest.empty and rest.max() < 80:
            v = v.mask(v.isin([88, 99]))
        df[c] = v
    return df


def drop_constant(df, cols, dropped, tag):
    keep = []
    for c in cols:
        if df[c].nunique(dropna=True) <= 1:
            dropped[c] = f"{tag}: constant or empty after matching"
        else:
            keep.append(c)
    return keep


# ----------------------------------------------------------------------------- per cohort
def build_aibl():
    lab = rd(SRC / "Labels" / "AIBL_Diagnosis.csv")
    cli = rd(SRC / "Clinical" / "AIBL" / "clinical.csv")
    dropped = {
        "RID": "Clinical: identifier (used for joining)",
        "SITEID": "Clinical: site identifier",
        "VISCODE": "Clinical: visit code (used for joining)",
        "PTDOB": "Clinical: date of birth (converted to age_at_pet)",
        "APRECEIVE": "Clinical: APOE sample logistics (date received), not a subject property",
        "APAMBTEMP": "Clinical: APOE sample logistics (shipping temperature), not a subject property",
        "MH16SMOK": "Clinical: label leakage, missing-value pattern (empty for 52% of CN but 15-21% of "
                    "MCI/AD baseline rows)",
    }
    visit_map = {"Base": "bl", "18 Mo": "m18", "36 Mo": "m36", "54 Mo": "m54"}
    lab = lab.assign(VISCODE=lab["pet_visit"].map(visit_map))
    df = lab.merge(cli, left_on=["subject_id", "VISCODE"], right_on=["RID", "VISCODE"], how="left")
    # Sex, date of birth, APOE and medical history are recorded at baseline only, and nearly all
    # follow-up scans belong to MCI/AD subjects, so leaving them empty would let the missing mask
    # give the diagnosis away. Carry the baseline values to every visit of the same subject and
    # remove the scans of subjects that have no baseline record at all.
    static = ["PTGENDER", "PTDOB", "APGEN1", "APGEN2"] + [c for c in cli.columns if c.startswith("MH")]
    base = cli.groupby("RID")[static].first()
    for c in static:
        df[c] = df[c].fillna(df["subject_id"].map(base[c]))
    no_base = df["PTGENDER"].isna()
    print(f"AIBL: {int(no_base.sum())} label rows removed (no baseline clinical record): "
          f"{df.loc[no_base, 'DIAGNOSIS'].value_counts().to_dict()}")
    df = df[~no_base].reset_index(drop=True)
    dob_year = pd.to_numeric(df["PTDOB"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    df["age_at_pet"] = pd.to_datetime(df["pet_acquisition_date"]).dt.year - dob_year
    clin_cols = ["age_at_pet"] + [c for c in cli.columns if c not in dropped]
    for c in clin_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").mask(lambda s: s == -4)
    meta = dict(subject="subject_id", visit="pet_visit", pet_id="pet_scan_id", mri_id="mri_scan_id")
    return df, clin_cols, dropped, meta, "AIBL", "AIBL"


NACC_LEAK = {
    "CDR (B4)": "MEMORY ORIENT JUDGMENT COMMUN HOMEHOBB PERSCARE CDRLANG COMPORT",
    "NPI-Q (B5)": "DEL DELSEV HALL HALLSEV AGIT AGITSEV DEPD DEPDSEV ANX ANXSEV ELAT ELATSEV APA APASEV "
                  "DISN DISNSEV IRR IRRSEV MOT MOTSEV NITE NITESEV APP APPSEV",
    "GDS (B6)": "NOGDS SATIS DROPACT EMPTY BORED SPIRITS AFRAID HAPPY HELPLESS STAYHOME MEMPROB WONDRFUL "
                "WRTHLESS ENERGY HOPELESS BETTER NACCGDS",
    "FAQ (B7)": "BILLS TAXES SHOPPING GAMES STOVE MEALPREP EVENTS PAYATTN REMDATES TRAVEL",
    "clinician judgement of symptoms (B9)": "DECSUB DECIN DECCLCOG COGMEM COGORI COGJUDG COGLANG COGVIS COGATTN "
        "COGFLUC COGOTHR NACCCOGAGE COGMODE NACCCOGF DECCLBE BEAPATHY BEDEP BEANX BEIRRIT BEAGIT BEVHALL "
        "BEVWELL BEDEL BEDISIN BEPERCH BEREM BEOTHR BEMODE NACCBEHF DECCLMOT MOGAIT MOFALLS MOSLOW MOTREM "
        "MOMODE NACCMOTF MOMOALS COURSE FRSTCHG LBDEVAL FTLDEVAL",
    "neuropsychological tests (C2)": "UDSBENTC UDSBENTD UDSBENRS ANIMALS VEG TRAILA TRAILARR TRAILALI TRAILB "
        "TRAILBRR TRAILBLI UDSVERFC UDSVERFN UDSVERNF UDSVERLC UDSVERLR UDSVERLN UDSVERTN UDSVERTE UDSVERTI "
        "CRAFTVRS CRAFTURS DIGFORCT DIGFORSL DIGBACCT DIGBACLS CRAFTDVR CRAFTDRE CRAFTDTI CRAFTCUE MINTTOTS "
        "MINTTOTW MINTSCNG MINTSCNC MINTPCNG MINTPCNC",
    "diagnosis form and biomarker conclusions (D1)": "DXMETHOD DEPTREAT BRNINJ AMYLCSF CSFTAU AMYLPET TAUPETAD "
        "TPETFTLD FDGAD FDGFTLD MRFTLD HIPPATR DATSCAN IMAGLINF IMAGLAC IMAGMACH IMAGMICH NACCWMHSEV OTHBIOM "
        "OTHMUT NACCADMU PREVSTK STROKDEC STKIMAG INFNETW INFWMH ESSTREM ESSTREIF DOWNSIF HUNTIF PRIONIF "
        "OTHCOG OTHCOGIF",
    "AD medication (implies a diagnosis)": "NACCADMD",
    "cognitive test (MoCA items, C2)": "MOCAVIS MOCATRAI MOCACUBE MOCACLOC MOCACLON MOCACLOH MOCANAMI MOCAREGI "
        "MOCADIGI MOCALETT MOCASER7 MOCAREPE MOCAFLUE MOCAABST MOCARECN MOCARECC MOCARECR MOCAORDT MOCAORMO "
        "MOCAORYR MOCAORDY MOCAORPL MOCAORCT",
    "examiner's etiological signs (B8)": "CVDSIGNS CORTDEF SIVDFIND CVDMOTL POSTCORT PSPCBS GAITNPH APRAXL APRAXR",
    "type of residence (care setting)": "RESIDENC",
}
# INDEPEND (level of independence) is related to the diagnosis but deliberately kept in NACC and
# OASIS (user decision, 2026-12-09; the thesis OASIS package uses it as well).


def build_nacc():
    lab = rd(SRC / "Labels" / "NACC_Diagnosis.csv")
    cli = rd(SRC / "Clinical" / "NACC" / "clinical.csv")
    dropped = {
        "IMG_visit_pair_id": "Clinical: identifier (used for joining)",
        "IMG_pet_image_id": "Clinical: identifier", "IMG_mri_image_id": "Clinical: identifier",
        "IMG_DIAGNOSIS": "Clinical: the diagnosis label itself",
        "NACCID": "Clinical: identifier", "NACCADC": "Clinical: center identifier",
        "BIRTHMO": "Clinical: birth month (age is NACCAGE)", "BIRTHYR": "Clinical: birth year (age is NACCAGE)",
    }
    for group, cols in NACC_LEAK.items():
        for c in cols.split():
            dropped[c] = f"Clinical: label leakage, {group}"
    # one PET can be paired with several MRIs: keep the closest MRI
    lab = lab.sort_values("absolute_days_difference").drop_duplicates("pet_image_id", keep="first")
    df = lab.merge(cli, left_on="visit_pair_id", right_on="IMG_visit_pair_id", how="left")
    clin_cols = [c for c in cli.columns if c not in dropped]
    df = uds_missing_to_nan(df, clin_cols)
    # columns asked in only one UDS form version / at the first visit: their missing pattern alone
    # predicts AD vs CN (AUC 0.68), so columns empty for more than 30% of the scans are removed
    sparse = [c for c in clin_cols if df[c].isna().mean() > 0.3]
    for c in sparse:
        dropped[c] = "Clinical: label leakage, missing-value pattern (empty for more than 30% of scans)"
    clin_cols = [c for c in clin_cols if c not in sparse]
    meta = dict(subject="NACCID_x" if "NACCID_x" in df else "NACCID", visit="visit_pair_id",
                pet_id="pet_image_id", mri_id="mri_image_id")
    return df, clin_cols, dropped, meta, "NACC", "NACC"


def build_oasis():
    lab = rd(SRC / "Labels" / "OASIS3_Diagnosis.csv")
    cli = rd(SRC / "Clinical" / "OASIS" / "clinical.csv")
    dropped = {}
    for c in cli.columns:
        p = c.split("_")[0]
        if c in ("pet_id", "mr_id", "subject"):
            dropped[c] = "Clinical: identifier (used for joining)"
        elif c in ("tracer",):
            dropped[c] = "Clinical: PET tracer (handled in the PET block)"
        elif c in ("pet_day", "mr_day", "gap_days") or c.endswith("_days_from_mri"):
            dropped[c] = "Clinical: scan/assessment timing"
        elif c.startswith("DIAGNOSIS"):
            dropped[c] = "Clinical: the diagnosis label itself"
        elif p == "dx":
            dropped[c] = "Clinical: label leakage, clinical diagnosis form"
        elif p == "psy":
            dropped[c] = "Clinical: label leakage, neuropsychological tests"
        elif p == "cdr":
            dropped[c] = "Clinical: label leakage, CDR"
        elif p == "gds":
            dropped[c] = "Clinical: label leakage, GDS"
        elif p == "npiq":
            dropped[c] = "Clinical: label leakage, NPI-Q"
        elif c in ("a1_REASON", "a1_REFER", "a1_LEARNED", "a1_PRESTAT", "a1_PRESPART"):
            dropped[c] = "Clinical: label leakage, reason for visit / referral source"
        elif c == "a1_RESIDENC":
            dropped[c] = "Clinical: label leakage, type of residence (care setting)"
        elif c in ("demo_AgeatEntry", "demo_age_at_mri"):
            dropped[c] = "Clinical: redundant age (demo_age_at_pet is kept)"
    # one PET can be paired with several MRIs: keep the closest MRI
    lab = lab.sort_values("gap_days", key=lambda s: s.abs()).drop_duplicates("pet_id", keep="first")
    df = lab.merge(cli.drop(columns=["subject", "tracer", "pet_day", "mr_day", "gap_days", "DIAGNOSIS"],
                            errors="ignore"), on=["pet_id", "mr_id"], how="left")
    df["demo_HAND"] = df["demo_HAND"].map({"R": 1, "L": 2, "B": 3})
    clin_cols = [c for c in cli.columns if c not in dropped]
    df = uds_missing_to_nan(df, clin_cols)
    meta = dict(subject="subject", visit="pet_id", pet_id="pet_id", mri_id="mr_id")
    return df, clin_cols, dropped, meta, "OASIS3", "OASIS"


# ----------------------------------------------------------------------------- assemble
ADNI_PHASES = ["ADNIGO", "ADNI2", "ADNI3", "ADNI4"]


def build_adni():
    """ADNIGO + ADNI2 + ADNI3 + ADNI4 as one cohort.

    Only the clinical columns present in all four phases are used (plus the parental dementia
    history, recorded under different names in GO/2 and 3/4). Columns collected in some phases
    only would make the missing-value pattern encode the phase, and the phases differ strongly
    in diagnosis mix (ADNIGO is 66% MCI).
    Static subject attributes (sex, handedness, education, ethnicity, race, family history) are
    recorded at enrolment only, so later visits / rollover subjects are filled from the same PTID.
    The age column is the age at the demographic assessment and is constant within a phase; it is
    converted to the age at the PET scan from the subject's nearest dated reference.
    """
    labs, clis = [], []
    for ph in ADNI_PHASES:
        lab = rd(SRC / "Labels" / f"{ph}_Diagnosis.csv")
        cli = rd(SRC / "Clinical" / ph / "clinical.csv")
        fam_m = "FHQ_FHQMOM" if "FHQ_FHQMOM" in cli else "FAMHXPAR_MOTHDEM"
        fam_d = "FHQ_FHQDAD" if "FHQ_FHQDAD" in cli else "FAMHXPAR_FATHDEM"
        cli = cli.rename(columns={fam_m: "family_mother_dementia", fam_d: "family_father_dementia"})
        cli["phase"] = ph
        labs.append(lab)
        clis.append(cli)
    lab = pd.concat(labs, ignore_index=True)
    common = set.intersection(*[set(c.columns) for c in clis])
    phase_only = sorted(set().union(*[set(c.columns) for c in clis]) - common)
    cli = pd.concat([c[sorted(common)] for c in clis], ignore_index=True)

    dropped = {
        "IMG_pet_scan_id": "Clinical: identifier (used for joining)",
        "IMG_mri_scan_id": "Clinical: identifier (used for joining)",
        "PTID": "Clinical: identifier (subject key)", "RID": "Clinical: identifier",
        "VISCODE": "Clinical: visit code", "VISCODE2": "Clinical: visit code",
        "phase": "Clinical: ADNI phase (kept out of the features: confounded with diagnosis mix)",
        "VITALS_VSWTUNIT": "Clinical: unit of weight (weight converted to kg)",
        "VITALS_VSTMPUNT": "Clinical: unit of temperature (temperature converted to Celsius)",
        "VITALS_VSTMPSRC": "Clinical: how temperature was taken (measurement metadata)",
        "age_at_demographic_assessment_years_approx": "Clinical: age at enrolment, constant within a "
                                                      "phase (converted to age_at_pet)",
    }
    for c in phase_only:
        dropped[c] = "Clinical: collected in only some ADNI phases (missingness would encode the phase)"

    df = lab.merge(cli, left_on="pet_scan_id", right_on="IMG_pet_scan_id", how="left")
    num = [c for c in common if c not in dropped and c != "PTDEMOG_PTRACCAT"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").mask(lambda s: s.isin([-1, -4]))
    # race: ADNI4 allows several answers ("1|5"); ADNI code 6 = more than one race
    race = df["PTDEMOG_PTRACCAT"].astype(str).str.replace(".0", "", regex=False)
    race = race.where(~race.str.contains(r"\|"), "6")
    df["PTDEMOG_PTRACCAT"] = pd.to_numeric(race, errors="coerce").mask(lambda s: s.isin([-1, -4, 7, 9]))
    # family history: 2 = "don't know"
    for c in ("family_mother_dementia", "family_father_dementia"):
        df[c] = df[c].mask(df[c] == 2)
    # units: weight 1 = lb, 2 = kg; temperature 1 = F, 2 = C
    df["weight_kg"] = np.where(df["VITALS_VSWTUNIT"] == 1, df["VITALS_VSWEIGHT"] * 0.453592,
                               df["VITALS_VSWEIGHT"])
    df["temperature_c"] = np.where(df["VITALS_VSTMPUNT"] == 1, (df["VITALS_VSTEMP"] - 32) / 1.8,
                                   df["VITALS_VSTEMP"])
    # unit recorded wrongly: a "Celsius" value above 45 is Fahrenheit; then keep plausible ranges
    t = df["temperature_c"]
    df["temperature_c"] = np.where(t > 45, (t - 32) / 1.8, t)
    df["temperature_c"] = df["temperature_c"].where(df["temperature_c"].between(33, 42))
    df["weight_kg"] = df["weight_kg"].where(df["weight_kg"].between(30, 250))
    dropped["VITALS_VSWEIGHT"] = "Clinical: replaced by weight_kg"
    dropped["VITALS_VSTEMP"] = "Clinical: replaced by temperature_c"
    # static attributes: fill within subject
    static = ["PTDEMOG_PTGENDER", "PTDEMOG_PTHAND", "PTDEMOG_PTEDUCAT", "PTDEMOG_PTETHCAT",
              "PTDEMOG_PTRACCAT", "family_mother_dementia", "family_father_dementia"]
    df = df.sort_values(["subject_id", "pet_acquisition_date"]).reset_index(drop=True)
    df[static] = df.groupby("subject_id")[static].transform(lambda s: s.ffill().bfill())
    # age at PET: reference = (age at assessment, first PET date of that subject in that phase)
    df["pet_date"] = pd.to_datetime(df["pet_acquisition_date"])
    age = df["age_at_demographic_assessment_years_approx"]
    refs = (df[age.notna()].groupby(["subject_id", "phase"])
              .agg(ref_age=("age_at_demographic_assessment_years_approx", "first"),
                   ref_date=("pet_date", "min")).reset_index())
    def age_at(row):
        r = refs[refs.subject_id == row.subject_id]
        if r.empty:
            return np.nan
        same = r[r.phase == row.phase]
        ref = same.iloc[0] if len(same) else r.iloc[(r.ref_date - row.pet_date).abs().argmin()]
        return ref.ref_age + (row.pet_date - ref.ref_date).days / 365.25
    df["age_at_pet"] = df.apply(age_at, axis=1)
    clin_cols = ["age_at_pet", "weight_kg", "temperature_c"] + [
        c for c in sorted(common) if c not in dropped]
    df["visit"] = df["dataset"].astype(str) + "_" + df["pet_visit"].astype(str)
    meta = dict(subject="subject_id", visit="visit", pet_id="pet_scan_id", mri_id="mri_scan_id")
    return df, clin_cols, dropped, meta, ADNI_PHASES, ADNI_PHASES


def assemble(builder, name):
    df, clin_cols, dropped, meta, pet_dir, mri_dir = builder()
    pet, pet_cols, pet_dropped, n_bad_pet = pet_features(pet_dir)
    mri, mri_cols, mri_dropped = mri_features(mri_dir)
    n_label_rows = len(df)
    df = df[df["DIAGNOSIS"].isin(LABEL_MAP)].copy()
    n_unlabelled = n_label_rows - len(df)
    df["DIAGNOSIS"] = df["DIAGNOSIS"].map(LABEL_MAP)
    df[meta["pet_id"]] = df[meta["pet_id"]].astype(str)
    df[meta["mri_id"]] = df[meta["mri_id"]].astype(str)
    df = df.drop(columns=[c for c in ("tracer",) if c in df.columns])  # PET measurements carry the tracer
    df = (df.merge(pet, left_on=meta["pet_id"], right_on="image_id", how="inner").drop(columns="image_id")
            .merge(mri, left_on=meta["mri_id"], right_on="image_id", how="inner", suffixes=("", "_mri"))
            .drop(columns="image_id"))
    df = df.drop_duplicates(meta["pet_id"]).reset_index(drop=True)
    clin_cols = drop_constant(df, clin_cols, dropped, "Clinical")
    mri_cols_kept = drop_constant(df, mri_cols, mri_dropped, "MRI")

    tracers = sorted(df["tracer"].dropna().unique())
    for t in tracers:
        df[f"TRACER_{t}"] = (df["tracer"] == t).astype(float)
    tracer_cols = [f"TRACER_{t}" for t in tracers]

    out = pd.DataFrame({
        "subject": df[meta["subject"]].astype(str),
        "visit": df[meta["visit"]].astype(str),
        "pet_id": df[meta["pet_id"]],
        "mri_id": df[meta["mri_id"]],
        "tracer": df["tracer"],
        "DIAGNOSIS": df["DIAGNOSIS"],
    })
    feats = pd.concat([df[clin_cols].apply(pd.to_numeric, errors="coerce"),
                       df[mri_cols_kept].apply(pd.to_numeric, errors="coerce"),
                       df[pet_cols + tracer_cols].apply(pd.to_numeric, errors="coerce")], axis=1)
    out = pd.concat([out, feats], axis=1)

    all_dropped = {**dropped, **pet_dropped, **mri_dropped}
    stats = {
        "cohort": name,
        "label_rows": n_label_rows, "unlabelled_rows_removed": n_unlabelled,
        "pet_scans_failed_qc_removed": n_bad_pet,
        "samples": len(out), "subjects": int(out["subject"].nunique()),
        "diagnosis": out["DIAGNOSIS"].value_counts().to_dict(),
        "tracer": out["tracer"].value_counts().to_dict(),
        "n_clinical": len(clin_cols), "n_mri": len(mri_cols_kept),
        "n_pet_suvr": len(pet_cols), "n_tracer_onehot": len(tracer_cols),
        "pet_nan_fraction": float(out[pet_cols].isna().mean().mean()),
        "clinical_nan_fraction": float(out[clin_cols].isna().mean().mean()),
    }
    for variant, pcols in ((name.lower(), pet_cols + tracer_cols), (f"{name.lower()}_notracer", pet_cols)):
        d = OUT / variant
        d.mkdir(parents=True, exist_ok=True)
        cols = list(out.columns[:6]) + clin_cols + mri_cols_kept + pcols
        out[cols].to_csv(d / "samples.csv", index=False)
        (d / "feature_columns.json").write_text(json.dumps({
            "subject_col": "subject", "visit_col": "visit", "label_col": "DIAGNOSIS",
            "clinical": clin_cols, "mri": mri_cols_kept, "pet": pcols}, indent=1))
        (d / "dropped_columns.json").write_text(json.dumps(all_dropped, indent=1))
        (d / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats, all_dropped


if __name__ == "__main__":
    import sys
    todo = {"ADNI": build_adni, "AIBL": build_aibl, "NACC": build_nacc, "OASIS": build_oasis}
    names = sys.argv[1:] or list(todo)
    for name in names:
        builder = todo[name]
        stats, dropped = assemble(builder, name)
        print(json.dumps(stats))
