"""Build the OASIS-3 cohort: amyloid PET paired with raw T1w MRI.

Runs entirely offline -- no network access. Reads the session inventories in
lists/ and writes the cohort to the output directory.

Everything downloaded later is RAW imaging: PET is the reconstructed dynamic
series, MRI is the unprocessed T1w. OASIS FreeSurfer derivatives are not used;
FreeSurfer is expected to be run separately.

PAIRING RULE (1:1, nearest in time)
-----------------------------------
For each amyloid PET session, pick the temporally nearest MR session belonging
to the same subject. One MRI may serve several PET sessions; each PET gets
exactly one MRI. Ties are broken toward the earlier MR date so the result is
reproducible.

WHY NOT USE PUP'S OWN MRId
--------------------------
pup_list.csv covers only 1843 PET sessions, whereas OASIS-3 publishes 2027
amyloid PET sessions. Pairing by time picks up the extra 184 (about +180 pairs
and +70 subjects at every window). Measured gap distributions are nearly
identical (median 0 d both ways; 90th percentile 100 vs 101 d) and the two
approaches disagree on only 49 pairs, so this is not a quality tradeoff.
When pup_list.csv is present its QC values are carried through as reference
columns only.

FILTER CHAIN
------------
  S0  amyloid PET  (label matches OAS3xxxx_{PIB|AV45}_dxxxx)
  S0b PET not listed in exclude_pet.txt
  S1  subject has at least one usable MR session
  S2  gap to nearest MRI <= --max-gap  (skipped when the flag is omitted)

Exclusions come from three sources, all optional, all read automatically, and
all unioned together:

  lists/exclude_pet.txt   curated PET labels   (--exclude-pet)
  lists/exclude_mr.txt    curated MR labels    (--exclude-mr)
  log/verify_problems.txt verify_download.py's findings, rows marked PERMANENT
  log/failed_raw.txt      download_raw.py's failures, rows that mean "no T1w"

A dropped PET leaves the cohort entirely. A dropped MR makes its PET sessions
re-pair to the next-nearest MRI.

The two automatic sources close the loop without hand-curation: a session whose
data is wrong in a way re-downloading cannot fix (image and frame-timing table
disagree, MR with no T1w) is dropped the next time the cohort is built. Pass
--no-auto-exclude to ignore them.

Some MR sessions exist on OASIS-3 but carry no T1w scan at all (only T2star,
FLAIR, dwi and so on). This cannot be known offline -- the session inventories
do not record which scans a session contains -- so it surfaces during download
as `FAIL mri <id> no T1w scan (present: FLAIR)`.

Two sources of exclusions are read automatically, and their union is applied:

  <lists>/exclude_mr.txt     a curated list, one label per line, # for comments
  <log>/failed_raw.txt       download_raw.py's failure log; rows whose reason
                             contains "no T1w scan" or "no matching files".
                             Older locations (scripts/, lists/) still accepted.
  <log>/verify_problems.txt  verify_download.py's findings; rows whose verdict
                             column is PERMANENT.

So the normal loop is: download -> re-run build_cohort.py -> download again.
The second build_cohort.py run picks up the failures by itself and re-pairs
those PET sessions to the next-nearest MRI. Pass --no-auto-exclude to disable
this, or --exclude-mr FILE to point at a different curated list.

Sessions with MRI but no amyloid PET never enter: the chain starts from PET.

OUTPUT
------
  <out>/pairs.csv      the cohort, one row per (PET, MRI) pair
  <out>/dropped.csv    every excluded session with its reason
  <out>/rule.md        rules, per-step counts, gap distribution

USAGE
-----
  python3 build_cohort.py                     # no gap limit; gap_days recorded
  python3 build_cohort.py --max-gap 90        # also filter on the gap
  python3 build_cohort.py --subjects 3        # first 3 subjects only

PATHS
-----
  --lists DIR   inventory directory. Auto-detected: <root>/oasis_dl/lists,
                then <root>/lists.   (<root> = parent of the scripts directory)
  --out   DIR   cohort output directory, default <root>/cohort

  --exclude-pet FILE   PET session labels to drop, one per line (# starts a
                       comment). Defaults to <lists>/exclude_pet.txt.
  --exclude-mr FILE    MR session labels to treat as unavailable, one per line
                       (# starts a comment). Defaults to <lists>/exclude_mr.txt
                       when that file exists.
  --no-auto-exclude    do not read <log>/failed_raw.txt
  --log DIR            run logs, default <root>/log. "none" disables logging.
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent          # the scripts directory
ROOT = HERE.parent
LOG = ROOT / "log"                              # run logs and failure lists


def default_lists():
    """Inventory directory: prefer <root>/oasis_dl/lists, fall back to <root>/lists."""
    for c in (ROOT / "oasis_dl" / "lists", ROOT / "lists", ROOT):
        if (c / "pet_sessions.csv").exists() or (c / "pet_all.csv").exists():
            return c
    return ROOT / "oasis_dl" / "lists"


L = default_lists()
OUT = ROOT / "cohort"

EXCLUDE_MR = set()        # from --exclude-mr  / <lists>/exclude_mr.txt
EXCLUDE_PET = set()       # from --exclude-pet / <lists>/exclude_pet.txt

PET_RE = re.compile(r"^(OAS3\d{4})_(PIB|AV45)_d(\d+)$")
MR_RE = re.compile(r"^(OAS3\d{4})_MR_d(\d+)$")
WINDOWS = (30, 90, 120, 180, 360, None)

COLS_BASE = ["pet_id", "pet_acc", "subject", "tracer", "pet_day",
             "mr_id", "mr_acc", "mr_day", "gap_days",
             "n_mr_subject", "n_mr_within_90d"]
# Added only when pup_list.csv is present: PUP cross-reference and QC values.
COLS_PUP = ["had_pup", "pup_mr_id", "same_as_pup", "mocoError", "regError"]


# ----------------------------------------------------------------------- log
class _Tee:
    """Mirror everything printed to a timestamped file under the log directory."""

    def __init__(self, stream, path):
        self.stream, self.fh = stream, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def isatty(self):
        return self.stream.isatty()


def start_log(logdir, name):
    """Tee stdout into <logdir>/<name>.log, appending a dated separator for each
    run. Returns the path, or None when the directory cannot be created
    (logging is never fatal)."""
    try:
        d = Path(logdir).expanduser().resolve()
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.log"
        new_file = not p.exists() or p.stat().st_size == 0
        sys.stdout = _Tee(sys.stdout, p)
        sys.stdout.fh.write(("" if new_file else "\n")
                            + "=" * 72 + "\n"
                            + f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  "
                            + " ".join(sys.argv) + "\n"
                            + "=" * 72 + "\n")
        sys.stdout.fh.flush()
        return p
    except OSError:
        return None


def pick(*names):
    """Resolve a list filename, preferring the first name that exists."""
    for n in names:
        if (L / n).exists():
            return L / n
    return L / names[0]


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): v for k, v in r.items()}
                for r in csv.DictReader(f)]


def day(s):
    """Extract the days-from-entry number out of an OASIS session label."""
    m = re.search(r"_d(\d+)", s or "")
    return int(m.group(1)) if m else None


def load_exclusions(path):
    """Read MR labels to skip, one per line, # for comments."""
    if path is None or not Path(path).exists():
        return set()
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


# Failure reasons that mean "this MR session can never give us a T1w", as
# opposed to a transient network problem which a re-run would fix.
PERMANENT = ("no T1w scan", "no matching files")


def load_verify(path):
    """Harvest PERMANENT findings from verify_download.py's problem list.

    Format is TAB-separated: kind, label, verdict, reason.
    Returns (pet_labels, mr_labels).
    """
    pet, mr = set(), set()
    if path is None or not Path(path).exists():
        return pet, mr
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3 and parts[2].strip() == "PERMANENT":
            (pet if parts[0].strip() == "pet" else mr).add(parts[1].strip())
    return pet, mr


def load_failed(path):
    """Harvest permanently-unusable MR labels from download_raw.py's failure log.

    Format is TAB-separated: kind, label, reason.
    """
    if path is None or not Path(path).exists():
        return set()
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3 and parts[0].strip() == "mri" \
                and any(k in parts[2] for k in PERMANENT):
            out.add(parts[1].strip())
    return out


def load():
    missing = [n for n, o in (("pet_sessions.csv", "pet_all.csv"),
                              ("mr_sessions.csv", "mr_all.csv"))
               if not (L / n).exists() and not (L / o).exists()]
    if missing:
        raise SystemExit(f"ERROR: {L} is missing: {', '.join(missing)}")

    pets = []
    for r in read_csv(pick("pet_sessions.csv", "pet_all.csv")):
        m = PET_RE.match(r.get("label") or "")
        if m and r.get("ID"):
            pets.append(dict(pet_id=r["label"], pet_acc=r["ID"], subject=m.group(1),
                             tracer=m.group(2), pet_day=int(m.group(3))))

    mrs = defaultdict(list)
    n_excluded = 0
    for r in read_csv(pick("mr_sessions.csv", "mr_all.csv")):
        m = MR_RE.match(r.get("label") or "")
        if m and r.get("ID"):
            if r["label"] in EXCLUDE_MR:
                n_excluded += 1
                continue
            mrs[m.group(1)].append((int(m.group(2)), r["label"], r["ID"]))
    for k in mrs:
        mrs[k].sort()
    if n_excluded:
        print(f"excluded {n_excluded} MR session(s) listed as having no T1w\n")

    pup = {}
    if (L / "pup_list.csv").exists():
        for r in read_csv(L / "pup_list.csv"):
            tr = (r.get("tracer") or "").strip()
            pid = (r.get("PUP_PUPTIMECOURSEDATA ID") or "").strip()
            if tr in ("PIB", "AV45") and pid:
                a = pid.split("_")
                pup[f"{a[0]}_{tr}_{a[-1]}"] = dict(
                    pup_mr_id=(r.get("MRId") or "").strip(),
                    mocoError=r.get("mocoError", ""),
                    regError=r.get("regError", ""))

    return sorted(pets, key=lambda x: x["pet_id"]), mrs, pup


def pair(p, mrs):
    """Nearest MR session for this PET; ties go to the earlier date."""
    cand = mrs.get(p["subject"])
    if not cand:
        return None
    d, lab, acc = min(cand, key=lambda x: (abs(x[0] - p["pet_day"]), x[0]))
    return dict(mr_id=lab, mr_acc=acc, mr_day=d,
                gap_days=abs(d - p["pet_day"]),
                n_mr_subject=len(cand),
                n_mr_within_90d=sum(1 for x in cand
                                    if abs(x[0] - p["pet_day"]) <= 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gap", type=int, default=None, metavar="DAYS",
                    help="drop pairs whose PET-MRI gap exceeds this")
    ap.add_argument("--subjects", type=int, default=0, metavar="N",
                    help="keep only the first N subjects (sorted, reproducible)")
    ap.add_argument("--lists", default=None, metavar="DIR",
                    help="inventory directory (auto-detected by default)")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="cohort output directory, default ../cohort")
    ap.add_argument("--exclude-pet", default=None, metavar="FILE",
                    help="PET labels to drop; defaults to "
                         "<lists>/exclude_pet.txt when present")
    ap.add_argument("--exclude-mr", default=None, metavar="FILE",
                    help="MR labels to treat as unavailable; defaults to "
                         "<lists>/exclude_mr.txt when present")
    ap.add_argument("--no-auto-exclude", action="store_true",
                    help="do not read <log>/failed_raw.txt")
    ap.add_argument("--log", default=None, metavar="DIR",
                    help='run logs, default ../log; "none" disables')
    args = ap.parse_args()

    global L, OUT, EXCLUDE_MR, EXCLUDE_PET, LOG
    if args.log and args.log.lower() != "none":
        LOG = Path(args.log).expanduser().resolve()
    if args.log is None or args.log.lower() != "none":
        lp = start_log(LOG, "build_cohort")
        if lp:
            print(f"log    {lp}")
    if args.lists:
        L = Path(args.lists).expanduser().resolve()
    if args.out:
        OUT = Path(args.out).expanduser().resolve()
    print(f"lists  {L}")
    print(f"output {OUT}")
    ep_path = args.exclude_pet or (L / "exclude_pet.txt")
    EXCLUDE_PET = load_exclusions(ep_path)
    if EXCLUDE_PET:
        print(f"exclude {ep_path}  ({len(EXCLUDE_PET)} PET labels)")
    ex_path = args.exclude_mr or (L / "exclude_mr.txt")
    curated = load_exclusions(ex_path)
    if curated:
        print(f"exclude {ex_path}  ({len(curated)} MR labels)")

    auto = set()
    if not args.no_auto_exclude:
        vpath = LOG / "verify_problems.txt"
        vpet, vmr = load_verify(vpath)
        if vpet or vmr:
            new_p, new_m = vpet - EXCLUDE_PET, vmr - curated
            print(f"exclude {vpath}  (PERMANENT: {len(vpet)} PET, "
                  f"{len(vmr)} MR)")
            for x in sorted(new_p):
                print(f"        + PET {x}")
            for x in sorted(new_m):
                print(f"        + MR  {x}")
            EXCLUDE_PET |= vpet
            curated |= vmr
    if not args.no_auto_exclude:
        # Written by download_raw.py next to the scripts; older runs put it in
        # the lists directory, so both are accepted.
        # written by download_raw.py; older runs put it beside the scripts or
        # in the lists directory, so all three are accepted
        fpath = next((c for c in (LOG / "failed_raw.txt",
                                  HERE / "failed_raw.txt",
                                  L / "failed_raw.txt") if c.exists()),
                     LOG / "failed_raw.txt")
        auto = load_failed(fpath)
        if auto:
            new = auto - curated
            print(f"exclude {fpath}  ({len(auto)} MR labels with no usable T1w"
                  + (f", {len(new)} not in exclude_mr.txt" if new else "")
                  + ")")
            for x in sorted(new):
                print(f"        + {x}")
    EXCLUDE_MR = curated | auto
    print()

    pets, mrs, pup = load()
    cols = COLS_BASE + (COLS_PUP if pup else [])
    if not pup:
        print("No pup_list.csv found; pairs.csv will omit the PUP reference "
              "columns.\n")

    keep, drop, n = [], [], Counter()

    for p in pets:
        n["S0"] += 1
        if p["pet_id"] in EXCLUDE_PET:
            drop.append({**p, "reason": "S0b PET on the exclusion list"})
            continue
        n["S0b"] += 1

        m = pair(p, mrs)
        if m is None:
            drop.append({**p, "reason": "S1 subject has no usable MR session"})
            continue
        n["S1"] += 1

        u = pup.get(p["pet_id"], {})
        rec = {**p, **m,
               "had_pup": int(bool(u)),
               "pup_mr_id": u.get("pup_mr_id", ""),
               "same_as_pup": (int(u["pup_mr_id"] == m["mr_id"])
                               if u.get("pup_mr_id") else ""),
               "mocoError": u.get("mocoError", ""),
               "regError": u.get("regError", "")}

        if args.max_gap is not None and rec["gap_days"] > args.max_gap:
            drop.append({**rec,
                         "reason": f"S2 gap {rec['gap_days']}d > {args.max_gap}d"})
            continue
        n["S2"] += 1
        keep.append(rec)

    if args.subjects:
        ks = set(sorted({r["subject"] for r in keep})[:args.subjects])
        keep = [r for r in keep if r["subject"] in ks]

    # ----------------------------------------------------------------- write
    try:
        OUT.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"ERROR: cannot create output directory {OUT}: {e}")

    with open(OUT / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in keep:
            w.writerow(r)
    with open(OUT / "dropped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["reason"] + cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(drop, key=lambda x: (x["reason"], x["pet_id"])):
            w.writerow(r)

    # ------------------------------------------------------------ statistics
    gaps = sorted(r["gap_days"] for r in keep)
    pct = lambda q: gaps[min(int(len(gaps) * q), len(gaps) - 1)] if gaps else 0
    tr = Counter(r["tracer"] for r in keep)
    reuse = Counter(Counter(r["mr_id"] for r in keep).values())
    nopup = sum(1 for r in keep if not r["had_pup"])
    diff = sum(1 for r in keep if r["same_as_pup"] == 0)

    # Window table covers everything that passed S1, independent of --max-gap.
    allp = list(keep) + [d for d in drop if d["reason"].startswith("S2")]
    wtab = []
    for w in WINDOWS:
        sel = [r for r in allp if w is None or r["gap_days"] <= w]
        wtab.append((w, len(sel), len({r["subject"] for r in sel}),
                     len({r["mr_id"] for r in sel}),
                     Counter(r["tracer"] for r in sel)))

    o = [
        "# OASIS-3 cohort construction",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}  |  "
        f"`--max-gap` = {args.max_gap if args.max_gap is not None else 'unset (recorded only)'}"
        + (f"  |  `--subjects {args.subjects}`" if args.subjects else ""),
        "",
        "The data this cohort points at is **raw imaging**: PET is the "
        "reconstructed dynamic series (`*_pet.nii.gz`), MRI is the unprocessed "
        "`*_T1w.nii.gz`. OASIS FreeSurfer derivatives are not used; FreeSurfer "
        "is run separately.",
        "",
        "## Inputs",
        "",
        "| File | Role |",
        "|---|---|",
        "| `pet_sessions.csv` | every PET session on OASIS-3: label -> XNAT accession |",
        "| `mr_sessions.csv` | every MR session on OASIS-3: label -> XNAT accession |",
        "| `pup_list.csv` (optional) | OASIS PUP records; supplies reference columns only |",
        "",
        "## Pairing rule (1:1, nearest in time)",
        "",
        "For each amyloid PET session, take the temporally nearest MR session of "
        "the same subject. One MRI may serve several PET sessions; each PET gets "
        "exactly one MRI. Ties resolve to the earlier MR date, so the output is "
        "reproducible.",
        "",
        "### Why not reuse PUP's MRId",
        "",
        "| Approach | PET covered | pairs at <=90d | subjects at <=90d |",
        "|---|---|---|---|",
        "| PUP's own MRId | 1843 | 1630 | 930 |",
        "| nearest in time | **2027** | **1810** | **1000** |",
        "",
        "PUP processed only 1843 of the 2027 amyloid PET sessions OASIS-3 "
        "publishes. Pairing by time recovers the other 184 (about +180 pairs and "
        "+70 subjects at every window). Gap distributions are nearly identical "
        "(median 0 d both ways, 90th percentile 100 vs 101 d) and the two "
        "approaches disagree on 49 pairs, so this adds data without lowering "
        "pairing quality."
        + (f" {nopup} pairs in this cohort have no PUP record and therefore no "
           f"`mocoError` / `regError`." if pup else ""),
        "",
        "## Filter chain",
        "",
        "| Step | Condition | Remaining | Dropped here |",
        "|---|---|---|---|",
        f"| S0 | label matches `OAS3xxxx_{{PIB\\|AV45}}_dxxxx` | {n['S0']} | - |",
        f"| S0b | not in `exclude_pet.txt` | {n['S0b']} | {n['S0']-n['S0b']} |",
        f"| S1 | subject has at least one usable MR session | {n['S1']} | {n['S0b']-n['S1']} |",
        f"| S2 | "
        + (f"gap <= {args.max_gap} d" if args.max_gap is not None else "(not applied)")
        + f" | {n['S2']} | {n['S1']-n['S2']} |",
        "",
        f"**Final cohort: {len(keep)} pairs**  |  "
        f"{len({r['subject'] for r in keep})} subjects  |  "
        f"{len({r['mr_id'] for r in keep})} MR sessions",
        "",
        "FDG PET (127 sessions) is out of scope. Sessions with MRI but no amyloid "
        "PET never enter, because the chain starts from PET.",
        "",
        "## Exclusions",
        "",
        "| Reason | Count |",
        "|---|---|",
    ]
    for why, c in Counter(d["reason"] for d in drop).most_common():
        o.append(f"| {why} | {c} |")
    if not drop:
        o.append("| (none) | 0 |")
    o += [
        "",
        "Row-level detail is in `dropped.csv`.",
        "",
        "## Pairs by gap window",
        "",
        "Independent of `--max-gap`, for choosing a window later.",
        "",
        "| Window | Pairs | Subjects | MR sessions | PiB | AV45 |",
        "|---|---|---|---|---|---|",
    ]
    for w, c, s_, m_, t_ in wtab:
        o.append(f"| {'no limit' if w is None else f'<= {w} d'} | {c} | {s_} | {m_} "
                 f"| {t_['PIB']} | {t_['AV45']} |")
    o += [
        "",
        "AV45 barely moves across windows; the long tail is almost entirely early "
        "PiB scans.",
        "",
        "## Cohort composition",
        "",
        "- tracer: " + ", ".join(f"**{k}** {v}" for k, v in sorted(tr.items())),
        "- MRI reuse: " + ", ".join(f"{k} PET -> {v} MRI" for k, v in sorted(reuse.items())),
    ]
    if pup:
        o += [f"- with a PUP record: {sum(1 for r in keep if r['had_pup'])} "
              f"({diff} of them paired to a different MRI than PUP used)",
              f"- without a PUP record: {nopup} (no `mocoError` / `regError`)"]
    o += [
        "",
        "## PET-MRI gap distribution",
        "",
        f"median **{pct(.5)}** d  |  90th {pct(.9)}  |  95th {pct(.95)}  |  "
        f"max **{gaps[-1] if gaps else 0}**",
        "",
        "| Gap | Pairs | Share | Cumulative |",
        "|---|---|---|---|",
    ]
    cum = 0
    for lo, hi in ((0, 0), (1, 30), (31, 90), (91, 180), (181, 365), (366, 10**9)):
        c = sum(1 for g in gaps if lo <= g <= hi)
        cum += c
        lab = f"{lo}-{hi} d" if hi < 10**9 else f"> {lo-1} d"
        o.append(f"| {lab} | {c} | {100*c/len(gaps):.1f}% | {100*cum/len(gaps):.1f}% |"
                 if gaps else f"| {lab} | 0 | - | - |")
    o += [
        "",
        "`gap_days` is carried in `pairs.csv`, so a window can be applied at "
        "analysis time. A large gap means the MRI no longer reflects the brain at "
        "the time of the PET scan, which matters most for fast-atrophying regions "
        "(hippocampus, entorhinal cortex).",
        "",
        "## Next step",
        "",
        "```",
        "python3 download_raw.py USER --out <download dir> --threads 6",
        "```",
    ]
    # Keep blank lines: markdown needs them around headings and tables.
    (OUT / "rule.md").write_text("\n".join(o) + "\n", encoding="utf-8")

    # --------------------------------------------------------------- console
    print("Filter chain:")
    print(f"  S0  amyloid PET                {n['S0']:5d}")
    print(f"  S0b not excluded               {n['S0b']:5d}   (-{n['S0']-n['S0b']})")
    print(f"  S1  subject has usable MR      {n['S1']:5d}   (-{n['S0b']-n['S1']})")
    s2 = f"gap <= {args.max_gap}d" if args.max_gap is not None else "not applied"
    print(f"  S2  {s2:<27}{n['S2']:5d}   (-{n['S1']-n['S2']})")
    print(f"\n{len(keep)} pairs   {len({r['subject'] for r in keep})} subjects   "
          f"{len({r['mr_id'] for r in keep})} MR sessions")
    print(f"  tracer {dict(sorted(tr.items()))}")
    if pup:
        print(f"  with PUP record {sum(1 for r in keep if r['had_pup'])} "
              f"({diff} differ from PUP's choice), without {nopup}")
    if drop:
        print(f"  dropped {dict(Counter(d['reason'] for d in drop).most_common())}")
    if gaps:
        print(f"  gap: median {pct(.5)}d  90th {pct(.9)}d  max {gaps[-1]}d")
    print("\nPairs by window:")
    for w, c, s_, m_, t_ in wtab:
        print(f"  {('no limit' if w is None else '<=' + str(w) + 'd'):>9}  "
              f"{c:5d} pairs  {s_:5d} subjects   PiB {t_['PIB']:5d}  "
              f"AV45 {t_['AV45']:4d}")
    print(f"\n-> {OUT}/pairs.csv  dropped.csv  rule.md")


if __name__ == "__main__":
    main()
