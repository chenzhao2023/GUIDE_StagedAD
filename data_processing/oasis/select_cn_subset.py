"""Choose which MRI sessions go through FreeSurfer: every MCI and AD session, and a
subset of N cognitively normal (CN) subjects, one MRI each.

Runs entirely offline. Reads cohort/pairs.csv and the clinician diagnoses
(clinical/UDSd1/OASIS3_UDSd1_diagnoses.csv) and writes, next to pairs.csv:

  pairs_dx.csv            every pair within --max-gap, with the diagnosis of its MRI
  cn_selection.csv        the CN subjects taken, their MRI and why each was taken
  freesurfer_subset.txt   one mr_id per line; build_freesurfer_jobs.py keeps only these

DIAGNOSIS
---------
Same rule as data/data_processing_mri_pet_oasis.ipynb: per UDSd1 visit,
DEMENTED/PROBAD/POSSAD = 1 -> AD, any MCI flag = 1 -> MCI, NORMCOG = 1 -> CN,
else unknown (visit ignored). Each MRI takes the diagnosis of the subject's
nearest labelled visit (ties go to the earlier visit). A subject without any
labelled visit is "none" and is left out: there is no label to learn from.
(Such pairs are also excluded from pairs.csv via lists/exclude_pet.txt.)

CN SUBSET
---------
  1. subjects whose CN MRI is already finished or running in fs/ count first
     (so no finished work is thrown away), using that MRI
  2. the remaining places go to the other CN subjects in a fixed random order
     (seed 42). The order does not depend on N, so raising N later only adds
     subjects; the ones already chosen stay.
  Per subject the MRI with the smallest PET-MRI gap is used, then the one
  nearest to its diagnosis visit.

USAGE
-----
  python3 select_cn_subset.py --cn 400
  python3 build_freesurfer_jobs.py          # picks up freesurfer_subset.txt
"""
import argparse
import csv
import os
import random
from collections import Counter, defaultdict

MCI_COLS = ["MCIAMEM", "MCIAPLUS", "MCIAPLAN", "MCIAPATT", "MCIAPEX", "MCIAPVIS", "MCINON1",
            "MCIN1LAN", "MCIN1ATT", "MCIN1EX", "MCIN1VIS", "MCINON2", "MCIN2LAN", "MCIN2ATT",
            "MCIN2EX", "MCIN2VIS", "IMPNOMCI"]


def flag(r, col):
    try:
        return float(r.get(col) or 0) == 1
    except ValueError:
        return False


def label(r):
    if flag(r, "DEMENTED") or flag(r, "PROBAD") or flag(r, "POSSAD"):
        return "AD"
    if any(flag(r, c) for c in MCI_COLS):
        return "MCI"
    if flag(r, "NORMCOG"):
        return "CN"
    return None


def fs_state(fs, mr_id, running):
    log = f"{fs}/{mr_id}/scripts/recon-all.log"
    if os.path.exists(log) and "finished without error" in open(log, errors="ignore").read()[-4000:]:
        return "finished"
    return "running" if mr_id in running else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cn", type=int, required=True, metavar="N", help="number of CN subjects")
    ap.add_argument("--max-gap", type=int, default=180, metavar="DAYS",
                    help="PET-MRI gap window, as in build_freesurfer_jobs.py (default %(default)s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--root", default="/app/data/oasis_data", metavar="DIR")
    args = ap.parse_args()
    D = f"{args.root}/oasis_dl"
    fs = f"{args.root}/fs"
    running_dir = f"{args.root}/log/freesurfer_log/running"
    running = {f[:-4] for f in os.listdir(running_dir) if f.endswith(".out")} \
        if os.path.isdir(running_dir) else set()

    visits = defaultdict(list)                              # subject -> [(day, label)]
    with open(f"{D}/clinical/UDSd1/OASIS3_UDSd1_diagnoses.csv", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            lab = label(r)
            if lab:
                visits[r["OASISID"]].append((int(float(r["days_to_visit"])), lab))

    with open(f"{D}/cohort/pairs.csv", encoding="utf-8-sig") as fh:
        pairs = [r for r in csv.DictReader(fh)
                 if not args.max_gap or int(r["gap_days"]) <= args.max_gap]
    for r in pairs:
        v = visits.get(r["subject"])
        if v:
            day, lab = min(v, key=lambda x: (abs(x[0] - int(r["mr_day"])), x[0]))
            r.update(DIAGNOSIS=lab, dx_day=day, dx_gap=abs(day - int(r["mr_day"])))
        else:
            r.update(DIAGNOSIS="none", dx_day="", dx_gap="")

    mri = {}                                                # mr_id -> best pair of that MRI
    for r in pairs:
        cur = mri.get(r["mr_id"])
        if cur is None or int(r["gap_days"]) < int(cur["gap_days"]):
            mri[r["mr_id"]] = r
    cn_by_subject = defaultdict(list)
    for m, r in mri.items():
        if r["DIAGNOSIS"] == "CN":
            cn_by_subject[r["subject"]].append(r)
    best = lambda rs: min(rs, key=lambda r: (int(r["gap_days"]), r["dx_gap"], int(r["mr_day"])))

    chosen = {}                                             # subject -> (pair, why)
    for s, rs in sorted(cn_by_subject.items()):            # 1. already in fs/
        done = [r for r in rs if fs_state(fs, r["mr_id"], running)]
        if done:
            chosen[s] = (best(done), f"already {fs_state(fs, best(done)['mr_id'], running)}")
    order = sorted(cn_by_subject)
    random.Random(args.seed).shuffle(order)                 # 2. fixed random order
    for s in order:
        if len(chosen) >= args.cn:
            break
        if s not in chosen:
            chosen[s] = (best(cn_by_subject[s]), f"random (seed {args.seed})")
    if len(chosen) > args.cn:
        print(f"note: {len(chosen)} CN subjects are already processed, more than --cn {args.cn}")

    keep = sorted({m for m, r in mri.items() if r["DIAGNOSIS"] in ("MCI", "AD")}
                  | {r["mr_id"] for r, _ in chosen.values()})

    cols = list(pairs[0].keys())
    with open(f"{D}/cohort/pairs_dx.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(pairs)
    with open(f"{D}/cohort/cn_selection.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "mr_id", "gap_days", "dx_gap", "n_cn_mri_of_subject", "why"])
        for s, (r, why) in sorted(chosen.items()):
            w.writerow([s, r["mr_id"], r["gap_days"], r["dx_gap"], len(cn_by_subject[s]), why])
    tmp = f"{D}/cohort/freesurfer_subset.txt.tmp"
    with open(tmp, "w") as fh:
        fh.write(f"# select_cn_subset.py --cn {args.cn} --max-gap {args.max_gap} --seed {args.seed}\n")
        fh.write("\n".join(keep) + "\n")
    os.replace(tmp, f"{D}/cohort/freesurfer_subset.txt")

    n_mri = Counter(r["DIAGNOSIS"] for r in mri.values())
    kept = Counter(mri[m]["DIAGNOSIS"] for m in keep)
    print(f"pairs within {args.max_gap} d: {len(pairs)}, MRI {len(mri)}")
    print("MRI by diagnosis:      " + "  ".join(f"{k} {n_mri[k]}" for k in ("CN", "MCI", "AD", "none")))
    print("kept for FreeSurfer:   " + "  ".join(f"{k} {kept[k]}" for k in ("CN", "MCI", "AD", "none"))
          + f"   total {len(keep)}")
    print("CN subjects chosen:    " + ", ".join(f"{n} {w}" for w, n in
                                                Counter(w for _, w in chosen.values()).items()))
    print(f"-> {D}/cohort/freesurfer_subset.txt, cn_selection.csv, pairs_dx.csv")


if __name__ == "__main__":
    main()
