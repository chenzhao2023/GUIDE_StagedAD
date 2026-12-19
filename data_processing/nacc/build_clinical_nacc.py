"""Combine the NACC ADSP-PHC clinical tables and align them to the PET-MRI pairs.

Runs entirely offline. Reads the four clinical domains of the ADSP-PHC
Return-to-Cohort release (December 2024, ng00067.v15) and writes to
nacc_clinical/Clinical_sorted/:

  NACC_ADSP_PHC_clinical_combined.csv   every record of the four tables, one row
                                        per (NACCID, visit), every NACCID
  NACC_ADSP_PHC_clinical_matched.csv    one row per pair of
                                        NACC_amyloid_PET_MRI_pairs_within_180_days_downsamling.csv,
                                        same order, with all clinical columns
  NACC_ADSP_PHC_clinical_matched_noleak.csv
                                        the matched file without the columns that can
                                        leak the diagnosis label (see LABEL LEAKAGE)
  NACC_pairs_label.csv                  one row per pair, same order: the label

SOURCES
-------
Clinical domains (used):
  Cognition/NACC_ADSP_PHC_Cognition_2024.csv          per visit: memory, executive, language composites
  Biomarker/NACC_ADSP_PHC_Biomarker_2024.csv          one visit per NACCID: CSF AB42, tau, ptau
  Vascular_Risk/NACC_ADSP_PHC_VascularRisk_2024.csv   one visit per NACCID: BMI, hypertension, ... Framingham
  Neuropath/NACC_ADSP_PHC_Neuropath_2024.csv          one autopsy per NACCID, no visit number
Imaging domains (left out: derived from MRI/PET, not clinical):
  Imaging_DTI, Imaging_FLAIR, Imaging_PET, Imaging_T1

COMBINED FILE
-------------
The tables carry a visit number (NACCVNUM) but no visit date. The combined file
keeps every visit:

  * Cognition, Biomarker and Vascular_Risk are outer-joined on (NACCID, NACCVNUM),
    so each value stays on the visit it was measured at.
  * Neuropath has no visit number; it is joined on NACCID and repeated on every
    row of that subject.
  * has_cognition / has_biomarker / has_vascular / has_neuropath say which table
    contributed to a row (Neuropath: to the subject).

Rows are sorted by NACCID, NACCVNUM.

MATCHED FILES (one row per pair)
--------------------------------
Each row is one PET-MRI pair, in the order of the pairs file, keyed by
visit_pair_id, NACCID, pet_image_id and mri_image_id. The clinical record of the
pair's NACCID is attached; a participant with several pairs has the same values
on each of them.

  * Biomarker, Vascular_Risk and Neuropath have at most one record per NACCID,
    which is used as is.
  * Cognition has several visits per NACCID and no dates, so the visit nearest to
    the scans cannot be found. The last visit (highest NACCVNUM) is used: the
    pair's PET is from 2021-2025, the most recent scans of these participants.
  * <table>_NACCVNUM is the visit each table's values come from;
    cognition_n_visits is the number of Cognition visits of the participant.
  * has_* = 1 when the table has a record for the pair's NACCID, else 0, and its
    columns are empty.

The label DIAGNOSIS stays in the pairs file; join on visit_pair_id or use the
row order.

Column names are those of the source tables, so they can be looked up in the
*_DD_2024.xlsx dictionaries.

MISSING VALUES
--------------
Missing is an empty cell (NaN when read with pandas), the usual convention for
deep-learning pipelines that impute or mask downstream. The release uses no
sentinel codes (checked: no negative raw values, coded variables stay within the
ranges of the dictionaries), so nothing is recoded.

LABEL LEAKAGE
-------------
The label is DIAGNOSIS of the pairs file (HC / MCI / AD), the NACC clinical
diagnosis, which clinicians assign largely from cognitive testing.

  * Cognition (all columns): the composites are factor scores fitted to the
    neuropsychological battery items, the same information as MMSE-type scores
    that the diagnosis is based on.
  * Neuropath (all columns): autopsy findings. PHC_ADNC and PHC_REAG are the
    neuropathological AD diagnosis, and PHC_AgeDeath / PHC_INT reveal the time of
    death, information from after the scans.

The noleak file drops both and keeps Biomarker and Vascular_Risk.

LABEL FILE
----------
NACC_pairs_label.csv has the pair keys and DIAGNOSIS as in the pairs file (HC / MCI
/ AD), plus label with HC renamed CN as in the ADNI, AIBL and OASIS tables, and
label_code (CN 0, MCI 1, AD 2, the label_map of data_loader/dataloader.py).

USAGE
-----
  python3 build_clinical_nacc.py
"""
import os
import sys

import pandas as pd

BASE = "/app/data/nacc_data/nacc_dl/nacc_clinical"
SRC = os.path.join(BASE, "ADSP-PHC-122024-clinical")
OUT = os.path.join(BASE, "Clinical_sorted")
PAIRS = os.path.join(OUT, "NACC_amyloid_PET_MRI_pairs_within_180_days_downsamling.csv")

VISIT_TABLES = {
    "cognition": "Cognition/NACC_ADSP_PHC_Cognition_2024.csv",
    "biomarker": "Biomarker/NACC_ADSP_PHC_Biomarker_2024.csv",
    "vascular": "Vascular_Risk/NACC_ADSP_PHC_VascularRisk_2024.csv",
}
NEUROPATH = "Neuropath/NACC_ADSP_PHC_Neuropath_2024.csv"
KEY = ["NACCID", "NACCVNUM"]
PAIR_KEY = ["visit_pair_id", "NACCID", "pet_image_id", "mri_image_id"]
LEAK_TABLES = ["cognition", "neuropath"]     # see LABEL LEAKAGE
LABEL_NAME = {"HC": "CN", "MCI": "MCI", "AD": "AD"}
LABEL_CODE = {"CN": 0, "MCI": 1, "AD": 2}


def read(rel, key):
    d = pd.read_csv(os.path.join(SRC, rel), low_memory=False)
    dup = d.duplicated(key).sum()
    if dup:
        sys.exit(f"{rel}: {dup} duplicated {key} rows, expected one row per key")
    return d


def write(df, name):
    path = os.path.join(OUT, name)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(f"wrote {path}: {len(df)} rows, {df.NACCID.nunique()} NACCIDs, {df.shape[1]} columns")


def main():
    tables, source_cols = {}, {}
    int_cols = []      # integer in the source; joins with missing rows turn them into floats
    for name, rel in VISIT_TABLES.items():
        tables[name] = read(rel, KEY)
        print(f"{rel}: {len(tables[name])} rows, {tables[name].NACCID.nunique()} NACCIDs")
    tables["neuropath"] = read(NEUROPATH, ["NACCID"])
    print(f"{NEUROPATH}: {len(tables['neuropath'])} rows")
    for name, d in tables.items():
        source_cols[name] = [c for c in d.columns if c not in KEY]
        int_cols += [c for c in source_cols[name] if pd.api.types.is_integer_dtype(d[c])]
    flags = [f"has_{n}" for n in tables]

    # combined: one row per (NACCID, visit)
    combined = None
    for name in VISIT_TABLES:
        d = tables[name].assign(**{f"has_{name}": 1})
        combined = d if combined is None else combined.merge(d, on=KEY, how="outer")
    # a subject with only an autopsy record still gets a row (no visit number)
    combined = combined.merge(tables["neuropath"].assign(has_neuropath=1), on="NACCID", how="outer")
    combined[flags] = combined[flags].fillna(0).astype(int)
    combined[["NACCVNUM"] + int_cols] = combined[["NACCVNUM"] + int_cols].astype("Int64")
    data_cols = [c for c in combined.columns if c not in KEY + flags]
    combined = combined[KEY + flags + data_cols].sort_values(KEY, na_position="last").reset_index(drop=True)
    write(combined, "NACC_ADSP_PHC_clinical_combined.csv")

    # matched: one row per pair, one record per table and NACCID
    pairs = pd.read_csv(PAIRS)
    per_id = {}
    cog = tables["cognition"].sort_values(KEY)
    last = cog.drop_duplicates("NACCID", keep="last")
    per_id["cognition"] = last.merge(cog.groupby("NACCID").size().rename("cognition_n_visits").reset_index(), on="NACCID")
    for name in ["biomarker", "vascular"]:
        per_id[name] = tables[name]
    per_id["neuropath"] = tables["neuropath"]

    matched = pairs[PAIR_KEY].copy()
    cols = []
    for name, d in per_id.items():
        d = d.rename(columns={"NACCVNUM": f"{name}_NACCVNUM"})
        matched = matched.merge(d.assign(**{f"has_{name}": 1}), on="NACCID", how="left", validate="many_to_one")
        cols += [c for c in d.columns if c != "NACCID"]
        source_cols[name] = [c for c in d.columns if c != "NACCID"]
    if len(matched) != len(pairs) or not (matched.visit_pair_id.values == pairs.visit_pair_id.values).all():
        sys.exit("matched rows do not line up with the pairs file")
    matched[flags] = matched[flags].fillna(0).astype(int)
    to_int = [c for c in cols if c in int_cols or c.endswith("_NACCVNUM") or c == "cognition_n_visits"]
    matched[to_int] = matched[to_int].astype("Int64")
    matched = matched[PAIR_KEY + flags + cols]
    write(matched, "NACC_ADSP_PHC_clinical_matched.csv")

    subj = matched.drop_duplicates("NACCID")
    print(f"pairs: {len(pairs)}, NACCIDs: {len(subj)}, NACCIDs in no clinical table: {int((subj[flags].sum(axis=1) == 0).sum())}")
    for f in flags:
        print(f"  {f:15s} {int(matched[f].sum())} pairs, {int(subj[f].sum())} NACCIDs")

    leak_cols = [f"has_{t}" for t in LEAK_TABLES] + [c for t in LEAK_TABLES for c in source_cols[t]]
    noleak = matched.drop(columns=leak_cols)
    write(noleak, "NACC_ADSP_PHC_clinical_matched_noleak.csv")
    kept = [f for f in flags if f not in leak_cols]
    print(f"  dropped {len(leak_cols)} columns ({', '.join(LEAK_TABLES)}); "
          f"NACCIDs with no remaining data: {int((subj[kept].sum(axis=1) == 0).sum())}")

    unknown = sorted(set(pairs.DIAGNOSIS.dropna()) - set(LABEL_NAME))
    if pairs.DIAGNOSIS.isna().any() or unknown:
        sys.exit(f"pairs file: {pairs.DIAGNOSIS.isna().sum()} missing DIAGNOSIS, unknown values {unknown}")
    label = pairs[PAIR_KEY + ["DIAGNOSIS"]].copy()
    label["label"] = label.DIAGNOSIS.map(LABEL_NAME)
    label["label_code"] = label.label.map(LABEL_CODE)
    write(label, "NACC_pairs_label.csv")
    print("  " + ", ".join(f"{k} {v}" for k, v in label.label.value_counts().items()))


if __name__ == "__main__":
    main()
