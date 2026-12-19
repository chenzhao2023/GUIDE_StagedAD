"""Download, retry, verify and rebuild the cohort in one unattended run.

Chains the existing scripts and closes the loop between them:

  build_cohort.py  ->  download_raw.py  (+ one retry of what failed)
                   ->  verify_download.py --fix  (+ one re-download of what it flags)
                   ->  exclude what is still broken, rebuild the cohort, repeat

until a round adds no new exclusion. Excluding an MR session makes its PET
re-pair to the subject's next-nearest MRI, which the next round downloads, so
this usually takes two rounds.

WHY A LEDGER
------------
download_raw.py rewrites log/failed_raw.txt on every run, and verify_download.py
rewrites log/verify_problems.txt, each covering only the sessions in the current
cohort. A session excluded in round 1 is therefore missing from both files in
round 2, and a plain build_cohort.py run would bring it back. So every
exclusion is recorded once in log/excluded_sessions.tsv and passed to
build_cohort.py explicitly (--no-auto-exclude with generated exclude lists).

  permanent=1   re-downloading cannot help: MR without T1w, PET whose image and
                frame-timing table disagree, MRI that is not 3D, ...
  permanent=0   still broken after one retry (network, truncated transfer).
                These are retried again at the start of the next run.

verify_download.py notes (e.g. static 3D PET) are informational and never
exclude anything. Curated lists (<lists>/exclude_pet.txt, exclude_mr.txt) are
still honoured.

OUTPUT
------
  cohort/pairs.csv            final cohort (build_cohort.py)
  cohort/pair_changes.csv     every PET that, compared to a cohort built with no
                              exclusions, was removed or paired to another MRI,
                              with the reason
  cohort/freesurfer_jobs.sh   refreshed from the final cohort
  log/excluded_sessions.tsv   the ledger
  log/run_download.log        this script's output; each step also writes its own log

USAGE
-----
Log in with your own NITRC account (it needs OASIS-3 access):

  export NITRC_USER=<your NITRC username>
  read -s NITRC_PW; export NITRC_PW
  python3 run_download.py $NITRC_USER --password-env NITRC_PW
  python3 run_download.py --offline     # no network: rebuild and report from disk
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOG = ROOT / "log"
PY = sys.executable

DL_PERMANENT = ("no T1w scan", "no matching files")    # failed_raw.txt reasons
LEDGER_COLS = ["kind", "label", "permanent", "source", "reason", "added"]


# ----------------------------------------------------------------------- log
class _Tee:
    def __init__(self, stream, path):
        self.stream, self.fh = stream, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def start_log(name):
    LOG.mkdir(parents=True, exist_ok=True)
    p = LOG / f"{name}.log"
    sys.stdout = _Tee(sys.stdout, p)
    print("=" * 72 + f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S}  " + " ".join(sys.argv)
          + "\n" + "=" * 72)
    return p


def step(msg):
    print(f"\n--- {datetime.now():%H:%M:%S}  {msg}", flush=True)


def run(cmd):
    print("    $ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd]).returncode


# -------------------------------------------------------------------- ledger
class Ledger:
    def __init__(self, path):
        self.path, self.rows = path, {}

    def load(self):
        """Keep permanent entries; drop the others so this run retries them."""
        if not self.path.exists():
            return 0
        retried = 0
        with open(self.path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["permanent"] == "1":
                    self.rows[(r["kind"], r["label"])] = r
                else:
                    retried += 1
        return retried

    def add(self, kind, label, permanent, source, reason):
        """Record an exclusion. Returns True when it is new."""
        key = (kind, label)
        old = self.rows.get(key)
        if old and (old["permanent"] == "1" or not permanent):
            return False
        self.rows[key] = dict(kind=kind, label=label, permanent=int(permanent),
                              source=source, reason=reason,
                              added=f"{datetime.now():%Y-%m-%d %H:%M}")
        return old is None

    def labels(self, kind):
        return {l for k, l in self.rows if k == kind}

    def reason(self, kind, label):
        r = self.rows.get((kind, label))
        return f"{r['source']}: {r['reason']}" if r else ""

    def save(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, LEDGER_COLS, delimiter="\t")
            w.writeheader()
            for k in sorted(self.rows):
                w.writerow(self.rows[k])


# ------------------------------------------------------------- step outputs
def read_failed():
    """download_raw.py's failures: [(kind, label, reason)]."""
    p = LOG / "failed_raw.txt"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            out.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return out


def read_verify():
    """verify_download.py's problems, notes left out: [(kind, label, verdict, reason)]."""
    p = LOG / "verify_problems.txt"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 4 and (len(parts) < 5 or parts[4] != "note"):
            out.append(tuple(x.strip() for x in parts[:4]))
    return out


def lists_dir():
    """The inventory directory build_cohort.py picks by default."""
    for c in (ROOT / "oasis_dl" / "lists", ROOT / "lists", ROOT):
        if (c / "pet_sessions.csv").exists() or (c / "pet_all.csv").exists():
            return c
    return ROOT / "oasis_dl" / "lists"


def curated(kind):
    p = lists_dir() / f"exclude_{kind}.txt"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        lab = line.split("#", 1)[0].strip()
        if lab:
            out[lab] = f"curated {p.name}"
    return out


def read_pairs(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------- steps
def build_cohort(ledger, cohort_dir):
    """build_cohort.py with the ledger and the curated lists as its only exclusions."""
    files = {}
    for kind in ("pet", "mr"):
        lk = "pet" if kind == "pet" else "mri"
        f = LOG / f"exclude_{kind}_effective.txt"
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(f"# generated by run_download.py {datetime.now():%Y-%m-%d %H:%M}; "
                     "curated list + log/excluded_sessions.tsv\n")
            for lab, why in sorted(curated(kind).items()):
                fh.write(f"{lab}  # {why}\n")
            for lab in sorted(ledger.labels(lk)):
                fh.write(f"{lab}  # {ledger.reason(lk, lab)[:120]}\n")
        files[kind] = f
    cmd = [PY, "-I", HERE / "build_cohort.py", "--out", cohort_dir, "--no-auto-exclude",
           "--exclude-pet", files["pet"], "--exclude-mr", files["mr"]]
    if run(cmd) != 0:
        sys.exit("build_cohort.py failed")


def download(args):
    """One download_raw.py pass. Returns its failures."""
    (LOG / "failed_raw.txt").unlink(missing_ok=True)     # absent afterwards = no failures
    rc = run([PY, "-I", HERE / "download_raw.py", args.user, "--password-env", args.password_env,
              "--out", args.out, "--threads", args.threads])
    if rc != 0:
        sys.exit("download_raw.py failed (authentication or cohort error), see log/download_raw.log")
    return read_failed()


def verify(args, fix):
    (LOG / "verify_problems.txt").unlink(missing_ok=True)
    run([PY, "-I", HERE / "verify_download.py", "--out", args.out] + (["--fix"] if fix else []))
    return read_verify()


def one_round(args, ledger, rnd):
    """Download (+retry), verify (+re-download). Returns the number of new exclusions."""
    new = 0
    if not args.offline:
        step(f"round {rnd}: download")
        fails = download(args)
        retry = [f for f in fails if not any(k in f[2] for k in DL_PERMANENT)]
        if retry:
            step(f"round {rnd}: {len(retry)} failed transfer(s), retrying once")
            fails = download(args)
        for kind, label, why in fails:
            perm = any(k in why for k in DL_PERMANENT)
            new += ledger.add(kind, label, perm, "download_raw",
                              why if perm else f"failed twice: {why}")

    step(f"round {rnd}: verify" + ("" if args.offline else " --fix"))
    probs = verify(args, fix=not args.offline)
    transient = {(k, l) for k, l, v, _ in probs if v == "TRANSIENT"}
    if transient and not args.offline:
        step(f"round {rnd}: {len(transient)} session(s) flagged, re-downloading once")
        download(args)
        step(f"round {rnd}: verify again")
        probs = verify(args, fix=False)
    reasons = defaultdict(list)
    for kind, label, v, why in probs:
        reasons[(kind, label, v == "PERMANENT")].append(why)
    for (kind, label, perm), ws in reasons.items():
        why = "; ".join(ws)
        new += ledger.add(kind, label, perm, "verify_download",
                          why if perm or args.offline else f"still broken after re-download: {why}")
    return new


# -------------------------------------------------------------------- report
CATEGORIES = (                          # substring -> short label for the summary
    ("no T1w scan", "MR session has no T1w scan"),
    ("no matching files", "MR session has no T1w files"),
    ("volumes but .tsv declares", "PET image and frame-timing table disagree"),
    ("does not divide into", "PET 3D image does not match the frame count"),
    ("frames stacked along z", "PET frames stacked along z"),
    ("expected 3D", "MRI is not 3D"),
    ("failed twice", "download failed twice"),
    ("still broken after re-download", "still broken after re-download"),
    ("missing directory", "not downloaded"),
    ("no .done marker", "download incomplete"),
    ("curated", "curated exclusion list"),
)


def category(reason):
    return next((lab for k, lab in CATEGORIES if k in reason), reason[:60])


def report(args, ledger, cohort_dir):
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty.txt"
        empty.write_text("")
        run([PY, "-I", HERE / "build_cohort.py", "--out", tmp, "--no-auto-exclude",
             "--exclude-pet", empty, "--exclude-mr", empty, "--log", "none"])
        base = {r["pet_id"]: r for r in read_pairs(Path(tmp) / "pairs.csv")}
        never = read_pairs(Path(tmp) / "dropped.csv")      # unpairable even with no exclusions
    final = {r["pet_id"]: r for r in read_pairs(cohort_dir / "pairs.csv")}
    cur = {"pet": curated("pet"), "mri": curated("mr")}

    def why(kind, label):
        return ledger.reason(kind, label) or cur[kind].get(label, "")

    mr_of = defaultdict(set)                  # every MR a subject was ever paired to
    for r in base.values():
        mr_of[r["subject"]].add(r["mr_id"])
    changes = []
    for pid, b in sorted(base.items()):
        f = final.get(pid)
        if f is None:
            reason = why("pet", pid) or "no usable MR session left: " + "; ".join(
                f"{m} ({why('mri', m) or '?'})" for m in sorted(mr_of[b["subject"]]))
            changes.append(dict(pet_id=pid, subject=b["subject"], change="removed",
                                mr_before=b["mr_id"], gap_before=b["gap_days"],
                                mr_after="", gap_after="", reason=reason))
        elif f["mr_id"] != b["mr_id"]:
            changes.append(dict(pet_id=pid, subject=b["subject"], change="re-paired",
                                mr_before=b["mr_id"], gap_before=b["gap_days"],
                                mr_after=f["mr_id"], gap_after=f["gap_days"],
                                reason=f"{b['mr_id']} excluded, {why('mri', b['mr_id']) or '?'}"))
    cols = ["pet_id", "subject", "change", "mr_before", "gap_before", "mr_after", "gap_after", "reason"]
    with open(cohort_dir / "pair_changes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(changes)

    step("summary")
    print(f"without exclusions  {len(base)} pairs   {len({r['mr_id'] for r in base.values()})} MR   "
          f"{len({r['subject'] for r in base.values()})} subjects")
    print(f"final cohort        {len(final)} pairs   {len({r['mr_id'] for r in final.values()})} MR   "
          f"{len({r['subject'] for r in final.values()})} subjects")
    for kind in ("pet", "mri"):
        labs = ledger.labels(kind) | set(cur[kind])
        print(f"\nexcluded {kind.upper()} sessions: {len(labs)}")
        for c, n in Counter(category(why(kind, l)) for l in labs).most_common():
            print(f"  {n:4d}  {c}")
    if never:
        print(f"\nPET never pairable: {len(never)}  (subject has no MR session on OASIS-3; not in pair_changes.csv)")
    for ch in ("removed", "re-paired"):
        sel = [c for c in changes if c["change"] == ch]
        print(f"\nPET {ch}: {len(sel)}")
        for c, n in Counter(category(c["reason"]) for c in sel).most_common():
            print(f"  {n:4d}  {c}")
        if ch == "re-paired" and sel:
            g = sorted(int(c["gap_after"]) for c in sel)
            print(f"        gap after re-pairing: median {g[len(g) // 2]} d, max {g[-1]} d, "
                  f"{sum(x > 365 for x in g)} over 365 d  (gap_days is in pairs.csv; filter at analysis time)")
    print(f"\n-> {cohort_dir / 'pairs.csv'}\n-> {cohort_dir / 'pair_changes.csv'}  (one row per change, with reason)"
          f"\n-> {ledger.path}")


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("user", nargs="?", help="NITRC username (not needed with --offline)")
    ap.add_argument("--password-env", default="NITRC_PW", metavar="VAR",
                    help="environment variable holding the NITRC password (default %(default)s)")
    ap.add_argument("--out", default=str(ROOT / "oasis_dl"), metavar="DIR",
                    help="download root (default %(default)s)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--offline", action="store_true",
                    help="no downloads: rebuild the cohort from what is on disk and report")
    args = ap.parse_args()
    if not args.offline:
        if not args.user:
            ap.error("NITRC username required (or --offline)")
        if not os.environ.get(args.password_env):
            ap.error(f"environment variable {args.password_env} is empty: "
                     f"read -s {args.password_env}; export {args.password_env}")
    args.out = str(Path(args.out).expanduser().resolve())
    cohort_dir = Path(args.out) / "cohort"

    print(f"log    {start_log('run_download')}")
    ledger = Ledger(LOG / "excluded_sessions.tsv")
    if ledger.path.exists():
        n = ledger.load()
        print(f"ledger {ledger.path}: {len(ledger.rows)} permanent exclusion(s)"
              + (f", {n} retryable dropped for a retry" if n else ""))
    else:
        # first run: start from what earlier manual runs already established
        for kind, label, why in read_failed():
            if any(k in why for k in DL_PERMANENT):
                ledger.add(kind, label, True, "download_raw", why)
        for kind, label, v, why in read_verify():
            if v == "PERMANENT":
                ledger.add(kind, label, True, "verify_download", why)
        print(f"ledger {ledger.path}: new, seeded with {len(ledger.rows)} permanent exclusion(s) "
              "from failed_raw.txt and verify_problems.txt")
    ledger.save()

    for rnd in range(1, args.max_rounds + 1):
        step(f"round {rnd}: build cohort")
        build_cohort(ledger, cohort_dir)
        new = one_round(args, ledger, rnd)
        ledger.save()
        if not new:
            print(f"\nround {rnd}: no new exclusions, cohort is final")
            break
        print(f"\nround {rnd}: {new} new exclusion(s), rebuilding the cohort")
    else:
        step("max rounds reached: final rebuild, some re-paired MRIs may not be downloaded yet")
        build_cohort(ledger, cohort_dir)
        verify(args, fix=False)

    report(args, ledger, cohort_dir)
    step("FreeSurfer job list")
    run([PY, "-I", HERE / "build_freesurfer_jobs.py", "--out", args.out])
    fs = ROOT / "fs"
    final_mr = {r["mr_id"] for r in read_pairs(cohort_dir / "pairs.csv")}
    orphans = sorted(d.name for d in fs.iterdir()
                     if d.is_dir() and d.name.startswith("OAS3") and d.name not in final_mr) \
        if fs.is_dir() else []
    if orphans:
        print(f"\n{len(orphans)} FreeSurfer output(s) in {fs} are no longer in the cohort "
              f"(kept, not deleted): {' '.join(orphans)}")


if __name__ == "__main__":
    main()
