"""Download raw OASIS-3 imaging: amyloid PET + raw T1w MRI.

Driven strictly by cohort/pairs.csv (produced by build_cohort.py). Every row in
that file is a pair whose PET and MRI are both known to be downloadable, so this
script applies no filtering of its own -- it just fetches what the cohort lists.

Everything fetched is RAW. OASIS FreeSurfer derivatives are not downloaded;
FreeSurfer is expected to be run separately.

WHAT IS FETCHED
---------------
PET   *_pet.nii.gz    reconstructed dynamic PET, before any PUP processing
      *_pet.json      BIDS sidecar: tracer, half-life, injected dose
      *_pet.tsv       frame timing table

MRI   *_T1w.nii.gz    unprocessed T1 structural scan
      *_T1w.json      acquisition parameters
      All T1w scans in a session are fetched. OASIS often acquires two runs of
      the same MPRAGE protocol; both are kept (recon-all accepts several -i
      inputs and averages them after motion correction).

OUTPUT
------
Defaults to <root>/oasis_raw. Use --out to place it elsewhere; on a shared
server the home directory is often quota-limited, so scratch or project storage
is usually the right target.

<out>/
    pet/<PET_ID>/   e.g. OAS3XXXX_AV45_d2430/  sub-..._pet.nii.gz .json .tsv
    mri/<MR_ID>/    e.g. OAS3XXXX_MR_d0129/    sub-..._T1w.nii.gz .json
    lists/          index_raw_pet.csv  index_raw_mri.csv

USAGE
-----
  python3 build_cohort.py                               # build the cohort first
  python3 download_raw.py USER --probe 3                # list only, no writes
  python3 download_raw.py USER --subjects 3 --threads 4 # small test run
  python3 download_raw.py USER --threads 6              # full run
  python3 download_raw.py USER --out /scratch/$USER/oasis_raw --threads 6

OPTIONS
-------
  --out DIR           download target, default ../oasis_raw
  --cohort PATH       cohort file, default <out or root>/cohort/pairs.csv
  --lists DIR         inventory directory (auto-detected by default)
  --log DIR           run logs and failed_raw.txt, default ../log;
                      "none" disables the run log
  --password-env VAR  read the password from this environment variable instead
                      of prompting -- required under nohup, where getpass has
                      no TTY
  --probe N           sample N of each kind, print real filenames and sizes,
                      write nothing, then project the full-run total
  --subjects N        first N subjects of the cohort only (sorted, reproducible)
  --max-gap D         extra gap limit on top of the cohort
  --only pet|mri      one kind only
  --max-gb G          stop dispatching new work once G GB has been fetched
  --threads N         concurrency. NITRC latency is high (a single request can
                      take 80 s), so throughput comes from parallelism rather
                      than bandwidth. 4-8 is the useful range; above 8 risks
                      rate limiting.

RESUMING
--------
Each completed directory gets a .done marker, so re-running skips finished work.
Failures are listed in <log>/failed_raw.txt and retried automatically on the
next run. build_cohort.py reads that same file and permanently excludes the MR
sessions that have no T1w at all. Downloads stream to a .part file and are renamed only when complete,
so an interrupted transfer never leaves a truncated file posing as a good one.
"""
import argparse
import csv
import getpass
import io
import os
import re
import shutil
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests
from requests.auth import HTTPBasicAuth

BASE = "https://www.nitrc.org/ir"
HERE = Path(__file__).resolve().parent          # the scripts directory
ROOT = HERE.parent
LOG = ROOT / "log"                              # run logs and failure lists


def _lists():
    """Inventory directory: prefer <root>/oasis_dl/lists, fall back to <root>/lists."""
    for c in (ROOT / "oasis_dl" / "lists", ROOT / "lists", ROOT):
        if (c / "pet_sessions.csv").exists() or (c / "pet_all.csv").exists():
            return c
    return ROOT / "oasis_dl" / "lists"


L = _lists()
OUT = ROOT / "oasis_raw"          # overridden by --out in main()

IMG_EXT = (".nii.gz", ".json", ".tsv")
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



_tl = threading.local()
_bytes = [0]
_lock = threading.Lock()
PROBE = VERBOSE = False


# ------------------------------------------------------------------- HTTP
def S(auth):
    """One requests.Session per thread, so connections are reused."""
    s = getattr(_tl, "s", None)
    if s is None:
        s = requests.Session()
        s.auth = auth
        s.headers["Accept-Encoding"] = "gzip"
        _tl.s = s
    return s


def get(auth, url, tries=3, timeout=(30, 300), stream=False):
    """GET with retries. Read timeout is generous: NITRC can take ~80 s."""
    last = None
    for i in range(tries):
        try:
            r = S(auth).get(url, timeout=timeout, stream=stream)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code in (401, 403):
                return None          # auth problem: retrying will not help
            r.close()
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(3 * (i + 1))
    if VERBOSE:
        print(f"\n    [!] {last}  {url}")
    return None


def listing(auth, url):
    """Fetch a ?format=csv listing. Returns None on failure or an HTML error page."""
    r = get(auth, url)
    if r is None or r.text.lstrip().startswith("<"):
        return None
    return list(csv.DictReader(io.StringIO(r.text)))


def download(auth, uri, dest):
    """Stream to <dest>.part, rename on success. A single PET file can be 200 MB,
    so the body is never held in memory."""
    r = get(auth, BASE + uri, stream=True)
    if r is None:
        return 0
    tmp = dest.with_name(dest.name + ".part")
    n = 0
    try:
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):      # 1 MB
                if chunk:
                    f.write(chunk)
                    n += len(chunk)
    except Exception:
        tmp.unlink(missing_ok=True)
        return 0
    finally:
        r.close()
    if n == 0:
        tmp.unlink(missing_ok=True)
        return 0
    with open(tmp, "rb") as f:
        if f.read(1) == b"<":        # server returned an HTML error page
            tmp.unlink(missing_ok=True)
            return 0
    tmp.replace(dest)
    with _lock:
        _bytes[0] += n
    return n


# ---------------------------------------------------------------- imaging
def scan_files(auth, acc, want_type):
    """List the target files across every scan of the given type in a session.

    Walks experiment -> scans -> scan/resources -> files. Returns
    ([(save_name, uri, size)], None) or (None, error_message). Name collisions
    between scans get a scan-id prefix so nothing is overwritten.
    """
    scans = listing(auth, f"{BASE}/data/experiments/{acc}/scans?format=csv")
    if scans is None:
        return None, "scan listing failed"
    hit = [s for s in scans
           if (s.get("type") or "").strip().lower() == want_type.lower()]
    if not hit:
        types = ",".join(sorted({(s.get("type") or "?").strip() for s in scans}))
        return None, f"no {want_type} scan (present: {types})"

    found, used = [], {}
    for sc in hit:
        sid = (sc.get("ID") or sc.get("xnat:imagescandata/id") or "").strip()
        res = listing(auth, f"{BASE}/data/experiments/{acc}/scans/{sid}"
                            f"/resources?format=csv")
        if res is None:
            continue
        for rs in res:
            lab = (rs.get("label") or "").strip()
            if lab not in ("NIFTI", "BIDS"):
                continue
            fls = listing(auth, f"{BASE}/data/experiments/{acc}/scans/{sid}"
                                f"/resources/{lab}/files?format=csv")
            for fl in fls or []:
                uri = fl.get("URI") or ""
                nm = (fl.get("Name") or uri).split("/")[-1]
                if not (nm and uri and nm.endswith(IMG_EXT)):
                    continue
                key = nm
                if key in used and used[key] != sid:
                    key = f"{sid}_{nm}"     # same filename in a different scan
                if key in used and used[key] == sid:
                    continue                # NIFTI and BIDS both carry the json
                used[key] = sid
                found.append((key, uri, int(fl.get("Size") or 0)))
    return (found, None) if found else (None, "no matching files")


def do_img(auth, kind, name, acc, scan_type):
    d = OUT / kind / name
    if (d / ".done").exists():
        return "skip", name, "", 0
    want, err = scan_files(auth, acc, scan_type)
    if want is None:
        return "fail", name, err, 0
    if PROBE:
        return "probe", name, want, sum(s for _, _, s in want)
    d.mkdir(parents=True, exist_ok=True)
    tot = sum(download(auth, u, d / n) for n, u, _ in want)
    nii = list(d.glob("*.nii.gz"))
    if not nii:
        return "fail", name, "no nii.gz retrieved", tot
    (d / ".done").touch()
    return "ok", name, f"{len(nii)} nii", tot


def do_pet(auth, name, acc):
    return do_img(auth, "pet", name, acc, "pet")


def do_mri(auth, name, acc):
    return do_img(auth, "mri", name, acc, "T1w")


# ------------------------------------------------------------------ cohort
def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): v for k, v in r.items()}
                for r in csv.DictReader(f)]


def build_jobs(args):
    """Read the cohort. No filtering happens here -- that is build_cohort.py's job."""
    if args.cohort:
        path = Path(args.cohort).expanduser().resolve()
    else:
        cands = [OUT / "cohort" / "pairs.csv", ROOT / "cohort" / "pairs.csv"]
        path = next((c for c in cands if c.exists()), cands[-1])
    if not path.exists():
        print(f"ERROR: cohort file not found: {path}")
        print("  looked in: " + "  ".join(
            str(c) for c in [OUT / "cohort" / "pairs.csv",
                             ROOT / "cohort" / "pairs.csv"]))
        print("  run first: python3 build_cohort.py [--out <dir>]")
        sys.exit(1)
    rows = read_csv(path)
    if not rows:
        print(f"ERROR: cohort file is empty: {path}")
        sys.exit(1)

    if args.max_gap is not None:
        before = len(rows)
        rows = [r for r in rows
                if not r.get("gap_days") or int(r["gap_days"]) <= args.max_gap]
        if before != len(rows):
            print(f"  --max-gap {args.max_gap}: cohort {before} -> {len(rows)} pairs")
    if args.subjects:
        ks = set(sorted({r["subject"] for r in rows})[:args.subjects])
        rows = [r for r in rows if r["subject"] in ks]

    pets = {r["pet_id"]: r["pet_acc"] for r in rows if r.get("pet_acc")}
    mris = {r["mr_id"]: r["mr_acc"] for r in rows if r.get("mr_acc")}
    meta = {r["pet_id"]: r for r in rows}
    return pets, mris, meta, rows, path


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("user", help="NITRC username")
    ap.add_argument("--out", default=None, metavar="DIR")
    ap.add_argument("--cohort", default=None, metavar="PATH")
    ap.add_argument("--lists", default=None, metavar="DIR")
    ap.add_argument("--log", default=None, metavar="DIR")
    ap.add_argument("--password-env", default=None, metavar="VAR")
    ap.add_argument("--probe", type=int, default=0, metavar="N")
    ap.add_argument("--subjects", type=int, default=0, metavar="N")
    ap.add_argument("--max-gap", type=int, default=None, metavar="D")
    ap.add_argument("--only", choices=("pet", "mri"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-gb", type=float, default=0, metavar="G")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args()
    if args.help:
        print(__doc__)
        sys.exit(0)

    global PROBE, VERBOSE, OUT, L, LOG
    PROBE, VERBOSE = args.probe > 0, args.verbose
    if args.log and args.log.lower() != "none":
        LOG = Path(args.log).expanduser().resolve()
    if args.log is None or args.log.lower() != "none":
        lp = start_log(LOG, "download_raw")
        if lp:
            print(f"log    {lp}")
    if args.lists:
        L = Path(args.lists).expanduser().resolve()
    print(f"lists  {L}")
    if args.out:
        OUT = Path(args.out).expanduser().resolve()
    print(f"target {OUT}")
    if not PROBE:
        try:
            OUT.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"ERROR: cannot create target directory: {e}")
            sys.exit(1)
    # Walk up to the first existing ancestor: under --probe the target may not
    # have been created yet.
    anc = OUT
    while not anc.exists() and anc != anc.parent:
        anc = anc.parent
    try:
        free = shutil.disk_usage(anc).free
        print(f"  {free/2**30:.0f} GB free"
              + (f" (measured at {anc})" if anc != OUT else "")
              + ("   WARNING: a full run needs about 320 GB"
                 if free < 320 * 2**30 else ""))
    except OSError as e:
        print(f"  free space unknown: {e}")
    if not OUT.exists():
        print("  (target does not exist yet; it is created on a real run)")

    if args.password_env:
        pw = os.environ.get(args.password_env, "")
        if not pw:
            print(f"ERROR: environment variable {args.password_env} is empty")
            sys.exit(1)
        print(f"password from ${args.password_env}")
    else:
        pw = getpass.getpass("NITRC password: ")
        if not pw:
            print("ERROR: no password read. If this terminal does not support "
                  "getpass, use --password-env.")
            sys.exit(1)
    auth = HTTPBasicAuth(args.user, pw)
    print("authenticating...", end="", flush=True)
    if get(auth, f"{BASE}/data/JSESSION", tries=2) is None:
        print(" FAILED (wrong username or password)")
        sys.exit(1)
    print(" ok")

    pets, mris, meta, rows, cpath = build_jobs(args)
    gaps = sorted(int(r["gap_days"]) for r in rows if r.get("gap_days"))
    print(f"\ncohort {cpath}")
    print(f"  {len(rows)} pairs   {len({r['subject'] for r in rows})} subjects   "
          f"PET {len(pets)}   MRI {len(mris)}")
    if gaps:
        print(f"  gap: median {gaps[len(gaps)//2]}d  "
              f"90th {gaps[int(len(gaps)*0.9)]}d  max {gaps[-1]}d")

    jobs = []
    if args.only in (None, "pet"):
        jobs += [("pet", k, v) for k, v in sorted(pets.items())]
    if args.only in (None, "mri"):
        jobs += [("mri", k, v) for k, v in sorted(mris.items())]
    if PROBE:
        sel = []
        for kind in ("pet", "mri"):
            sel += [j for j in jobs if j[0] == kind][:args.probe]
        jobs = sel
    print(f"{len(jobs)} tasks  {args.threads} threads"
          f"{'   [PROBE: nothing is written]' if PROBE else ''}\n")

    t0, st = time.time(), defaultdict(int)
    fails, psz = [], defaultdict(list)
    stop = threading.Event()
    fn = {"pet": do_pet, "mri": do_mri}

    def run(j):
        if stop.is_set():
            return j[0], ("skip", j[1], "stopped", 0)
        return j[0], fn[j[0]](auth, j[1], j[2])

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for n, fu in enumerate(as_completed(futs), 1):
            kind, (status, name, info, nb) = fu.result()
            st[status] += 1
            if status == "fail":
                fails.append((kind, name, info))
                print(f"  FAIL {kind:3} {name:34} {info}")
            elif status == "probe":
                psz[kind].append(nb)
                print(f"  {kind:3} {name:34} {nb/1048576:8.1f} MB")
                for f_, _, s_ in info:
                    print(f"       - {f_:48} {s_/1048576:8.2f} MB")
            elif not PROBE and (n % 10 == 0 or n == len(jobs)):
                el = time.time() - t0
                done = st["ok"] + st["fail"] or 1
                eta = (len(jobs) - n) / (done / el) / 60
                print(f"[{n:5d}/{len(jobs)}] ok={st['ok']} skip={st['skip']} "
                      f"fail={st['fail']}  {_bytes[0]/2**30:6.1f} GB  "
                      f"eta {eta:.0f} min ({eta/60:.1f} h)", flush=True)
            if args.max_gb and _bytes[0] / 2**30 >= args.max_gb and not stop.is_set():
                print(f"\n--max-gb {args.max_gb} reached; no new work dispatched")
                stop.set()

    print(f"\n{'='*64}\nelapsed {(time.time()-t0)/60:.1f} min   "
          f"downloaded {_bytes[0]/2**30:.2f} GB")
    print(f"ok {st['ok']}   skipped {st['skip']}   failed {st['fail']}")

    if PROBE:
        print("\nFull-run projection:")
        tot = 0
        for kind, cnt in (("pet", len(pets)), ("mri", len(mris))):
            v = psz.get(kind) or []
            if v and cnt:
                med = sorted(v)[len(v) // 2]
                tot += med * cnt
                print(f"  {kind:3}  median {med/1048576:7.1f} MB x {cnt:5d}"
                      f" = {med*cnt/2**30:7.1f} GB")
        print(f"  total approx {tot/2**30:.0f} GB")
        print("  (a 3-sample median is rough: AV45 runs ~193 MB, PiB ~107 MB,"
              " MRI ~15 MB per session)")
        return

    if fails:
        try:
            LOG.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        FAILED = LOG / "failed_raw.txt"
        FAILED.write_text(
            "\n".join(f"{k}\t{n}\t{w}" for k, n, w in fails) + "\n",
            encoding="utf-8")
        print(f"failures listed in {FAILED} (retried on re-run; permanent ones "
              f"are picked up by build_cohort.py)")

    # ------------------------------------------------------------- indexes
    (OUT / "lists").mkdir(parents=True, exist_ok=True)
    size = lambda d: sum(p.stat().st_size for p in d.iterdir() if p.is_file())

    if (OUT / "pet").exists():
        with open(OUT / "lists" / "index_raw_pet.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            # PUP reference columns appear only if the cohort carries them.
            extra = [c for c in ("had_pup", "same_as_pup", "mocoError", "regError")
                     if rows and c in rows[0]]
            w.writerow(["pet_id", "subject", "tracer", "pet_day", "mr_id", "mr_day",
                        "gap_days"] + extra
                       + ["n_nii", "has_json", "has_tsv", "bytes"])
            for d in sorted((OUT / "pet").iterdir()):
                if not (d / ".done").exists():
                    continue
                m = meta.get(d.name, {})
                w.writerow([d.name, m.get("subject", ""), m.get("tracer", ""),
                            m.get("pet_day", ""), m.get("mr_id", ""),
                            m.get("mr_day", ""), m.get("gap_days", "")]
                           + [m.get(c, "") for c in extra]
                           + [len(list(d.glob("*.nii.gz"))),
                              int(any(d.glob("*.json"))),
                              int(any(d.glob("*.tsv"))), size(d)])

    if (OUT / "mri").exists():
        pet_of = defaultdict(list)
        for r in rows:
            if r.get("mr_id"):
                pet_of[r["mr_id"]].append(r["pet_id"])
        with open(OUT / "lists" / "index_raw_mri.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["mr_id", "subject", "mr_day", "n_T1w", "has_json",
                        "n_pet_using", "pet_ids", "bytes"])
            for d in sorted((OUT / "mri").iterdir()):
                if not (d / ".done").exists():
                    continue
                u = pet_of.get(d.name, [])
                w.writerow([d.name, d.name[:8], d.name.split("_")[-1].lstrip("d"),
                            len(list(d.glob("*.nii.gz"))),
                            int(any(d.glob("*.json"))), len(u),
                            ";".join(sorted(u)), size(d)])

    print(f"indexes written to {OUT / 'lists'}")


if __name__ == "__main__":
    main()
