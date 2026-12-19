"""Which PET tracer does each AIBL sample use?

AIBL releases one acquisition-metadata table per amyloid tracer (ClinicalData/):
    aibl_pibmeta_01-Jun-2018.csv     PiB          (C-11)
    aibl_av45meta_01-Jun-2018.csv    AV45 / florbetapir (F-18)
    aibl_flutemeta_01-Jun-2018.csv   flutemetamol (F-18)
    aibl_navmeta_01-Jun-2018.csv     NAV4694      (C-11)
Each row is one scan: RID (= AIBL subject), VISCODE (bl, m18, ...), PBCONDCT (1 = conducted),
EXAMDATE (mm/dd/yyyy). There is no FDG table: AIBL distributes amyloid PET only.

Each sample of aibl_pet_clinical_aseg_package is keyed by its MRI Image Data ID. The PET scan
used for it is recovered exactly as data_check_aibl.ipynb chose it: the PUP parameter file of a
PET scan names the FreeSurfer directory (i.e. the MRI) it was processed with; among the PET
scans of one MRI, the first PET ID in sorted order with all three SUVR outputs was kept.

Two independent ways to assign the tracer:
  by_visit : the tracer table that has a conducted scan for (RID, VISCODE of the sample)
  by_date  : the tracer table whose EXAMDATE for that RID is within 7 days of the PET scan date
             (the date folder in the PET DICOM path)
Output: aibl_pet_clinical_aseg_package/aibl_pet_tracer_per_sample.csv
"""
import glob
import os
import re

import pandas as pd

CLIN = "/app/data/data_aibl_oasis/ClinicalData"
PUP = "/app/data/data_aibl_oasis/data/aibl/pup"
PKG = "/app/aibl_pet_clinical_aseg_package"
TRACERS = [("PiB", "pib"), ("AV45", "av45"), ("Flutemetamol", "flute"), ("NAV4694", "nav")]


def tracer_tables():
    rows = []
    for name, key in TRACERS:
        # a few rows have an unquoted comma in a free-text field; only the first 5 columns are needed
        d = pd.read_csv(f"{CLIN}/aibl_{key}meta_01-Jun-2018.csv", usecols=[0, 2, 3, 4],
                        on_bad_lines="skip")
        d.columns = ["RID", "VISCODE", "PBCONDCT", "EXAMDATE"]
        d = d[d.PBCONDCT == 1]
        d["RID"] = d.RID.astype(str)
        d["date"] = pd.to_datetime(d.EXAMDATE, format="%m/%d/%Y", errors="coerce")
        d["tracer"] = name
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def chosen_pet_per_mri(valid_mri):
    info = {}
    for p in glob.glob(f"{PUP}/pup_params/*.param"):
        t = open(p).read()
        pid = re.search(r'petid="?(\w+)', t).group(1)
        mri = re.search(r'fsdir="[^"]*/(I\d+)/mri"', t)
        loc = re.search(r'petdir="[^"]*/aibl_raw/(\d+)/([^/]+)/(\d{4}-\d{2}-\d{2})', t)
        if mri and loc:
            info.setdefault(pid, (mri.group(1), loc.group(1), loc.group(2), loc.group(3)))
    petids = sorted({os.path.basename(f).split("n_SUVR.txt")[0]
                     for f in glob.glob(f"{PUP}/pet_proc/*n_SUVR.txt")})
    chosen = {}
    for pid in petids:
        if pid not in info or info[pid][0] not in valid_mri or info[pid][0] in chosen:
            continue
        if all(os.path.exists(f"{PUP}/pet_proc/{pid}n_SUVR{s}.txt") for s in ("", "_RSF", "_PVC2C")):
            mri, rid, desc, date = info[pid]
            chosen[mri] = {"pet_id": pid, "pet_rid": rid, "pet_description": desc, "pet_date": date}
    return chosen


def main():
    m = pd.read_csv(f"{PKG}/image_data_id_subject_visit_mapping_clean.csv")
    m["Subject"] = m.Subject.astype(str)
    chosen = chosen_pet_per_mri(set(m["Image Data ID"]))
    tt = tracer_tables()
    out = []
    for _, r in m.iterrows():
        row = {"mri_image_id": r["Image Data ID"], "subject": r.Subject, "viscode": r.VISCODE,
               "diagnosis": r.Diagnosis, **chosen.get(r["Image Data ID"], {})}
        v = tt[(tt.RID == r.Subject) & (tt.VISCODE == r.VISCODE)]
        row["tracer_by_visit"] = "/".join(sorted(set(v.tracer))) or "unmatched"
        if "pet_date" in row:
            d = tt[tt.RID == r.Subject].copy()
            d["gap"] = (d.date - pd.Timestamp(row["pet_date"])).abs().dt.days
            d = d.dropna(subset=["gap"]).sort_values("gap")
            row["tracer_by_date"] = d.tracer.iloc[0] if len(d) and d.gap.iloc[0] <= 7 else "unmatched"
            row["date_gap_days"] = int(d.gap.iloc[0]) if len(d) else None
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(f"{PKG}/aibl_pet_tracer_per_sample.csv", index=False)
    print(f"{len(df)} samples -> {PKG}/aibl_pet_tracer_per_sample.csv")
    print("\nby visit:\n", df.tracer_by_visit.value_counts().to_string())
    print("\nby date:\n", df.tracer_by_date.value_counts().to_string())
    both = df[(df.tracer_by_visit != "unmatched") & (df.tracer_by_date != "unmatched")]
    print(f"\nagreement where both matched: {(both.tracer_by_visit == both.tracer_by_date).mean():.3f}"
          f" ({len(both)} samples)")


if __name__ == "__main__":
    main()
