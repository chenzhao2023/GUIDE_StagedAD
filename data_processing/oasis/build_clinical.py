"""Build one clinical feature table aligned to the cohort: one row per PET-MRI pair.

Runs entirely offline. Reads cohort/pairs.csv and the OASIS-3 clinical tables
downloaded by probe_clinical.py (clinical/<table>/*.csv), and writes next to
pairs.csv:

  clinical.csv           one row per pair (same order as pairs.csv), keyed by
                         pet_id / mr_id / subject, with the diagnosis label and
                         every usable clinical variable. Missing = empty cell.
  clinical_columns.csv   one row per column of clinical.csv: source table and
                         column, meaning (from the OASIS data dictionary), which
                         codes were turned into missing, % missing, label leakage.

VISIT MATCHING
--------------
Every clinical table except demographics is longitudinal (one row per visit,
days_to_visit from study entry, like the imaging). Per pair and per table the
visit nearest to the MRI date is taken (ties: the earlier visit), the same anchor
as the diagnosis label. If that visit is more than --window days away (default
365) the whole table is missing for that pair. <prefix>_days_from_mri records
the signed distance (visit day - MRI day) of the visit used.

MISSING VALUES
--------------
Missing is an empty cell (NaN when read with pandas), the usual convention for
deep-learning pipelines that impute or mask downstream. NACC/UDS sentinel codes
become missing:

  * codes documented in the data dictionary: 9 = Unknown / did not answer
    (UDSa1 items, NPI-Q items, GDS items, genetic and imaging-support items of
    UDSd1, parents' dementia), 8 = Unknown/not assessed (UDSd1 6a-7f), APOE 0
  * neuropsychological "could not be completed" codes 88, 95-98 (and 99): a value
    from that set is missing when it lies above the documented range of the
    test, or, without a documented range, above every other value of the column.
    So 88 s on Trail Making or 88 on Digit Symbol stay (real scores; checked: no
    spike at those values), while 97 on Benson delay (range 0-17) is missing.

Columns that are empty or constant across the cohort are dropped (listed in the
console output). Free-text duplicates (dx1-dx5 text, race text) and information
from the future (AgeatDeath) are left out.

LABEL LEAKAGE
-------------
UDSd1 *is* the clinical diagnosis and the CDR is part of its criteria (normal
cognition = global CDR 0). clinical_columns.csv marks them leak=label; MMSE and
the neuropsychological tests inform the diagnosis too (leak=partial). Do not use
leak=label columns as inputs when predicting CN/MCI/AD.

USAGE
-----
  python3 build_clinical.py                   # window 365 d
  python3 build_clinical.py --window 180
"""
import argparse
import csv
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from select_cn_subset import label            # same CN/MCI/AD rule as the FreeSurfer subset

# table key, file under clinical/, column prefix, dictionary sheets
TABLES = [
    ("demo", "demo/OASIS3_demographics.csv", "demo", ["demographics"]),
    ("UDSa1", "UDSa1/OASIS3_UDSa1_participant_demo.csv", "a1", ["UDSa1 v2 v3"]),
    ("UDSb4", "UDSb4/OASIS3_UDSb4_cdr.csv", "cdr", ["UDSb4 v2 v3"]),
    ("UDSb5", "UDSb5/OASIS3_UDSb5_npiq.csv", "npiq", ["UDSb5 v2 v3"]),
    ("UDSb6", "UDSb6/OASIS3_UDSb6_gds.csv", "gds", ["UDSb6 v2 v3"]),
    ("UDSd1", "UDSd1/OASIS3_UDSd1_diagnoses.csv", "dx", ["UDSd1 v3", "UDSd1 v2"]),
    ("psy", "pychometrics/OASIS3_UDSc1_cognitive_assessments.csv", "psy", ["pyschometircs"]),
]
DICTIONARY = "dictionaries/OASIS3_Clinical and Psychometrics_dictionary.xlsx"

SKIP = {"OASISID", "OASIS_session_label", "days_to_visit", "age at visit",
        "Subject_accession", "AgeatDeath", "race", "dx1", "dx2", "dx3", "dx4", "dx5"}
CATEGORICAL = {"demo": {"GENDER", "racecode", "HAND", "APOE", "ETHNIC", "daddem", "momdem"},
               "a1": {"REASON", "REFER", "LEARNED", "PRESTAT", "PRESPART", "LIVSIT", "LIVSITUA",
                      "INDEPEND", "RESIDENC", "MARISTAT"},
               "cdr": {"dx1_code", "dx2_code", "dx3_code", "dx4_code", "dx5_code"},
               "npiq": {"NPIQINF"}}
# documented low sentinel codes: {prefix: {column: codes}}
NINE = {9.0}
LOW_CODES = {
    "demo": {"daddem": NINE, "momdem": NINE, "APOE": {0.0}},
    "a1": {c: NINE for c in ("REASON", "REFER", "LIVSIT", "INDEPEND", "RESIDENC", "MARISTAT")},
    "npiq": {c: NINE for c in ("DEL", "DELSEV", "HALL", "HALLSEV", "AGIT", "AGITSEV", "DEPD", "DEPDSEV",
                               "ANX", "ANXSEV", "ELAT", "ELATSEV", "APA", "APASEV", "DISN", "DISNSEV",
                               "IRR", "IRRSEV", "MOT", "MOTSEV", "NITE", "NITESEV", "APP", "APPSEV")},
    "gds": {c: NINE for c in ("NOGDS", "SATIS", "DROPACT", "EMPTY", "BORED", "SPIRITS", "AFRAID", "HAPPY",
                              "HELPLESS", "STAYHOME", "MEMPROB", "WONDRFUL", "WRTHLESS", "ENERGY",
                              "HOPELESS", "BETTER")},
    "dx": {**{c: {8.0} for c in ("amylpet", "amylcsf", "fdgad", "hippatr", "taupetad", "csftau", "fdgftld",
                                 "tpetftld", "mrftld", "datscan", "othbiom", "imaglinf", "imaglac",
                                 "imagmach", "imagmich", "imagmwmh", "imagewmh")},
           **{c: NINE for c in ("admut", "ftldmut", "othmut", "ftldsubt", "stkimag", "infnetw", "infwmh",
                                "brnincte", "alcabuse")}},
}
HIGH_CODES = {88.0, 95.0, 96.0, 97.0, 98.0, 99.0}

# meaning of columns the OASIS dictionary leaves blank (standard NACC UDS definitions)
FALLBACK = {
    "AgeatEntry": "age in years at OASIS entry (day 0)", "EDUC": "years of education",
    "SES": "socioeconomic status, Hollingshead (1 highest - 5 lowest)", "racecode": "race (OASIS code)",
    "ETHNIC": "Hispanic or Latino (0 No, 1 Yes)", "AIAN": "race: American Indian / Alaska Native (0/1)",
    "ASIAN": "race: Asian (0/1)", "AA": "race: African American (0/1)", "WHITE": "race: White (0/1)",
    "daddem": "father had dementia (0 No, 1 Yes, 5 undocumented, 9 Unknown)",
    "momdem": "mother had dementia (0 No, 1 Yes, 5 undocumented, 9 Unknown)",
    "APOE": "APOE genotype, two alleles (e.g. 33 = e3/e3, 34 = e3/e4)",
    "MMSE": "Mini-Mental State Examination total (0-30, high = good)",
    **{f"dx{i}_code": f"clinician diagnosis {i} recorded with the CDR (OASIS code; text in source column dx{i})" for i in range(1, 6)},
    "srtfree": "Free and Cued Selective Reminding Test: free recall total (0-48)",
    "tma": "Trail Making Test A: seconds to complete (low = good)",
    "tmb": "Trail Making Test B: seconds to complete (low = good)",
    "trailb": "Trail Making Test B, older administration: seconds (low = good)",
    "digforct": "Number Span forward: correct trials (0-14)", "digforsl": "Number Span forward: longest span (0-9)",
    "digbacct": "Number Span backward: correct trials (0-14)", "digbacls": "Number Span backward: longest span (0-8)",
    "mocatots": "MoCA total (0-30, high = good)", "mocatrai": "MoCA trails (0-1)", "mocacube": "MoCA cube copy (0-1)",
    "mocacloc": "MoCA clock contour (0-1)", "mocaclon": "MoCA clock numbers (0-1)", "mocacloh": "MoCA clock hands (0-1)",
    "mocanami": "MoCA naming (0-3)", "mocaregi": "MoCA registration, words over two trials (0-10)",
    "mocadigi": "MoCA digit span (0-2)", "mocalett": "MoCA letter tapping (0-1)", "mocaser7": "MoCA serial 7s (0-3)",
    "mocarepe": "MoCA sentence repetition (0-2)", "mocaflue": "MoCA verbal fluency (0-1)",
    "mocaabst": "MoCA abstraction (0-2)", "mocarecn": "MoCA delayed recall, no cue (0-5)",
    "mocarecc": "MoCA delayed recall, category cue (0-5)", "mocarecr": "MoCA delayed recall, recognition (0-5)",
    "mocaordt": "MoCA orientation: date (0-1)", "mocaormo": "MoCA orientation: month (0-1)",
    "mocaoryr": "MoCA orientation: year (0-1)", "mocaordy": "MoCA orientation: day (0-1)",
    "mocaorpl": "MoCA orientation: place (0-1)",
    **{f"srt{i}{k}": f"Selective Reminding Test trial {i}: {'free' if k == 'f' else 'cued'} recall (0-16)"
       for i in (1, 2, 3) for k in "fc"},
    "trigram": "not described in the OASIS data dictionary", "spatial": "not described in the OASIS data dictionary",
}


def read_dictionary(path):
    """{sheet: {variable (lower): {'text': ..., 'values': ..., 'range': ...}}} from the xlsx, stdlib only."""
    if not os.path.exists(path):
        return {}
    M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(path)
    ss = ["".join(t.text or "" for t in si.iter(M + "t"))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M + "si")]
    names = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).find(M + "sheets")]
    col = lambda ref: sum((ord(ch) - 64) * 26 ** i
                          for i, ch in enumerate(reversed(re.match(r"[A-Z]+", ref).group())))
    out = {}
    for i, name in enumerate(names, 1):
        rows = []
        for r in ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).iter(M + "row"):
            d = {}
            for c in r.findall(M + "c"):
                v = c.find(M + "v")
                s = "" if v is None else (ss[int(v.text)] if c.get("t") == "s" else v.text)
                d[col(c.get("r"))] = " ".join(s.split())
            if d:
                rows.append([d.get(k, "") for k in range(1, max(d) + 1)])
            if len(rows) > 600:
                break
        head = next((r for r in rows if "Variable Name" in r), None)
        if head is None:
            continue
        idx = {h: head.index(h) for h in ("Variable Name", "Question", "Test", "Values", "Range") if h in head}
        get = lambda r, h: r[idx[h]] if h in idx and idx[h] < len(r) else ""
        out[name] = {get(r, "Variable Name").strip().lower(): {
            "text": get(r, "Question") or get(r, "Test"), "values": get(r, "Values"), "range": get(r, "Range")}
            for r in rows if r is not head and get(r, "Variable Name").strip()}
    return out


def num(s):
    s = (s or "").strip()
    if s in ("", ".", "NA", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return s                                              # categorical text (e.g. HAND)


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:.4g}"
    return v


def documented_max(info):
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", (info or {}).get("range", ""))
    return float(m.group(2)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "oasis_dl"), metavar="DIR",
                    help="download root holding cohort/ and clinical/ (default %(default)s)")
    ap.add_argument("--window", type=int, default=365, metavar="DAYS",
                    help="max |visit day - MRI day| for a clinical visit to count (default %(default)s)")
    args = ap.parse_args()
    D = os.path.abspath(args.out)
    C = f"{D}/clinical"

    with open(f"{D}/cohort/pairs.csv", encoding="utf-8-sig") as fh:
        pairs = list(csv.DictReader(fh))
    subjects = {r["subject"] for r in pairs}
    dictionary = read_dictionary(f"{C}/{DICTIONARY}")

    # diagnosis label: nearest labelled UDSd1 visit to the MRI (as in select_cn_subset.py)
    dx_visits = defaultdict(list)
    with open(f"{C}/UDSd1/OASIS3_UDSd1_diagnoses.csv", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            lab = label(r)
            if lab:
                dx_visits[r["OASISID"]].append((int(float(r["days_to_visit"])), lab))

    out = [{"pet_id": p["pet_id"], "mr_id": p["mr_id"], "subject": p["subject"], "tracer": p["tracer"],
            "pet_day": p["pet_day"], "mr_day": p["mr_day"], "gap_days": p["gap_days"]} for p in pairs]
    meta = [dict(column=c, source="pairs.csv", source_column=c, description=d, kind="key" if c.endswith("_id") or c == "subject" else "numeric" if c != "tracer" else "categorical", missing_codes="", leak="")
            for c, d in (("pet_id", "PET session"), ("mr_id", "MRI session"), ("subject", "OASIS subject"),
                         ("tracer", "amyloid tracer (PIB / AV45)"), ("pet_day", "PET day from entry"),
                         ("mr_day", "MRI day from entry"), ("gap_days", "|PET day - MRI day|"))]
    for o, p in zip(out, pairs):
        v = dx_visits.get(p["subject"])
        if v:
            day, lab = min(v, key=lambda x: (abs(x[0] - int(p["mr_day"])), x[0]))
            o["DIAGNOSIS"], o["DIAGNOSIS_days_from_mri"] = lab, day - int(p["mr_day"])
        else:
            o["DIAGNOSIS"], o["DIAGNOSIS_days_from_mri"] = "", ""
    meta += [dict(column="DIAGNOSIS", source="UDSd1", source_column="NORMCOG, DEMENTED, PROBAD, POSSAD, MCI*",
                  description="label: CN / MCI / AD from the nearest labelled UDSd1 visit to the MRI",
                  kind="label", missing_codes="", leak="label"),
             dict(column="DIAGNOSIS_days_from_mri", source="UDSd1", source_column="days_to_visit",
                  description="signed days from the MRI to the visit giving DIAGNOSIS", kind="numeric",
                  missing_codes="", leak="")]

    dropped = []
    for key, rel, pre, sheets in TABLES:
        with open(f"{C}/{rel}", encoding="utf-8-sig") as fh:
            rd = csv.DictReader(fh)
            cols = [c for c in rd.fieldnames if c not in SKIP]
            rows = [r for r in rd if r["OASISID"] in subjects]
        info = {}
        for c in cols:
            for sh in sheets:
                if c.lower() in dictionary.get(sh, {}):
                    info[c] = dictionary[sh][c.lower()]
                    break
        # high codes: missing above the documented range, else above every non-code value
        high = {}
        for c in cols:
            vals = [num(r[c]) for r in rows]
            vals = [v for v in vals if isinstance(v, float)]
            top = documented_max(info.get(c))
            if top is None:
                rest = [v for v in vals if v not in HIGH_CODES]
                top = max(rest) if rest else None
            high[c] = {h for h in HIGH_CODES if top is not None and h > top}
        low = LOW_CODES.get(pre, {})
        clean = lambda c, v: None if isinstance(v, float) and (v in low.get(c, ()) or v in high[c]) else v

        by_subject = defaultdict(list)
        timed = key != "demo"
        for r in rows:
            day = int(float(r["days_to_visit"])) if timed else 0
            by_subject[r["OASISID"]].append((day, r))
        for o, p in zip(out, pairs):
            cand = by_subject.get(p["subject"], [])
            hit = None
            if timed and cand:
                day, r = min(cand, key=lambda x: (abs(x[0] - int(p["mr_day"])), x[0]))
                if abs(day - int(p["mr_day"])) <= args.window:
                    hit = r
                    o[f"{pre}_days_from_mri"] = day - int(p["mr_day"])
            elif not timed and cand:
                hit = cand[0][1]
            if timed and hit is None:
                o[f"{pre}_days_from_mri"] = ""
            for c in cols:
                o[f"{pre}_{c}"] = clean(c, num(hit[c])) if hit else None
            if key == "demo":
                age = num(hit["AgeatEntry"]) if hit else None
                o["demo_age_at_mri"] = age + int(p["mr_day"]) / 365.25 if isinstance(age, float) else None
                o["demo_age_at_pet"] = age + int(p["pet_day"]) / 365.25 if isinstance(age, float) else None
                apoe = o.get("demo_APOE")
                o["demo_apoe4_count"] = float(str(int(apoe)).count("4")) if isinstance(apoe, float) else None

        leak = "label" if pre in ("dx", "cdr") else "partial" if pre == "psy" else ""
        if timed:
            meta.append(dict(column=f"{pre}_days_from_mri", source=key, source_column="days_to_visit",
                             description=f"signed days from the MRI to the {key} visit used", kind="numeric",
                             missing_codes="", leak=""))
        for c in cols:
            i = info.get(c, {})
            codes = sorted(low.get(c, set()) | high[c])
            meta.append(dict(column=f"{pre}_{c}", source=key, source_column=c,
                             description=" ".join(x for x in (i.get("text", ""), i.get("values", "") or i.get("range", "")) if x)
                             or FALLBACK.get(c, ""),
                             kind="categorical" if c in CATEGORICAL.get(pre, ()) else "numeric",
                             missing_codes=" ".join(fmt(x) for x in codes),
                             leak="partial" if (pre, c) == ("cdr", "MMSE") else leak))
        if key == "demo":
            meta += [dict(column="demo_age_at_mri", source="demo", source_column="AgeatEntry + mr_day/365.25",
                          description="age in years at the MRI", kind="numeric", missing_codes="", leak=""),
                     dict(column="demo_age_at_pet", source="demo", source_column="AgeatEntry + pet_day/365.25",
                          description="age in years at the PET", kind="numeric", missing_codes="", leak=""),
                     dict(column="demo_apoe4_count", source="demo", source_column="APOE",
                          description="number of APOE e4 alleles (0, 1, 2)", kind="numeric",
                          missing_codes="", leak="")]

    # drop columns that carry no information in this cohort
    keep_meta = []
    for m in meta:
        vals = [o.get(m["column"]) for o in out]
        present = [v for v in vals if v not in (None, "")]
        if m["kind"] not in ("key", "label") and len({fmt(v) for v in present}) <= 1:
            dropped.append(f"{m['column']} ({'empty' if not present else 'constant ' + fmt(present[0])})")
            continue
        m["pct_missing"] = f"{100 * (len(vals) - len(present)) / len(vals):.1f}"
        keep_meta.append(m)
    columns = [m["column"] for m in keep_meta]

    tmp = f"{D}/cohort/clinical.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for o in out:
            w.writerow([fmt(o.get(c)) for c in columns])
    os.replace(tmp, f"{D}/cohort/clinical.csv")
    with open(f"{D}/cohort/clinical_columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["column", "source", "source_column", "kind", "leak", "missing_codes",
                                "pct_missing", "description"])
        w.writeheader()
        w.writerows(keep_meta)

    from collections import Counter
    print(f"pairs       {len(out)} rows (cohort/pairs.csv), window {args.window} d around the MRI")
    print(f"label       {dict(Counter(o['DIAGNOSIS'] or 'none' for o in out))}")
    for key, rel, pre, sheets in TABLES:
        if key == "demo":
            n = sum(o.get("demo_GENDER") is not None for o in out)
        else:
            n = sum(o.get(f"{pre}_days_from_mri") not in ("", None) for o in out)
        k = sum(m["source"] == key for m in keep_meta)
        print(f"{key:6s}      {n:5d} pairs with a visit{'' if key == 'demo' else f' within {args.window} d'}, {k} columns")
    print(f"columns     {len(columns)} kept, {len(dropped)} dropped (empty or constant): {', '.join(dropped)}")
    print(f"-> {D}/cohort/clinical.csv\n-> {D}/cohort/clinical_columns.csv")


if __name__ == "__main__":
    main()
