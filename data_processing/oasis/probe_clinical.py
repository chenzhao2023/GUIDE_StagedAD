"""Inspect and download the OASIS-3 clinical / cognitive tables.

OASIS-3 stores its tabular data inside two pseudo MR sessions. Each table type
is exposed as a "scan" within them:

    OASIS3_data_files    CENTRAL04_E04187
        demo                        demographics
        UDSa1 a2 a3 a4g a4d a5      NACC UDS form A series (incl. medications)
        UDSb1 .. b9                 form B series (b4 = CDR, b5 = NPI-Q,
                                    b6 = GDS, b8 = neurological exam)
        UDSd1 d2                    clinical diagnosis
        pychometrics                psychometric tests (spelled as in the data)
        dictionaries                data dictionaries -- read these first
        DUT                         data use terms
        MRI-json PET-json CT-json   imaging inventories
        FS PUP Centiloid            OASIS's own derivatives
        PET-jsonAV1451 BRAAK
        PUP-AV1451 PUP-AV1451L      tau PET (not amyloid)

    OASIS_cohort_files   CENTRAL02_E06197
        CogNorm                     cognitively normal reference data

Hierarchy walked: experiment -> scans -> scan/resources -> files

USAGE
-----
  python3 probe_clinical.py USER                     # list every scan's files
  python3 probe_clinical.py USER --only demo,UDSb4,UDSd1,dictionaries
  python3 probe_clinical.py USER --get               # also download
  python3 probe_clinical.py USER --get --out <dir> \
      --only dictionaries,demo,UDSa1,UDSb4,UDSb5,UDSb6,UDSd1,pychometrics

The core clinical variables live in: demo, UDSa1 (demographics), UDSb4 (CDR),
UDSd1 (diagnosis), pychometrics (MMSE, Logical Memory, Trail Making, Boston
Naming, Digit Span), plus dictionaries to decode the column names.

OPTIONS
-------
  --get               download instead of only listing
  --only A,B,C        restrict to these scan names
  --out DIR           download target, default <root>/clinical
  --threads N         concurrency for the listing walk
  --password-env VAR  read the password from this environment variable
  --log DIR           run logs, default <root>/log; "none" disables

OUTPUT
------
  <out>/<scan>/<file>
"""
import argparse
import csv
import getpass
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests
from requests.auth import HTTPBasicAuth

BASE = "https://www.nitrc.org/ir"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "clinical"
LOG = ROOT / "log"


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

BOXES = [("OASIS3_data_files", "CENTRAL04_E04187"),
         ("OASIS_cohort_files", "CENTRAL02_E06197")]

ap = argparse.ArgumentParser()
ap.add_argument("user", help="NITRC username")
ap.add_argument("--get", action="store_true", help="download, not just list")
ap.add_argument("--only", default=None, help="comma-separated scan names")
ap.add_argument("--out", default=None, metavar="DIR")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--password-env", default=None, metavar="VAR")
ap.add_argument("--log", default=None, metavar="DIR",
                help='run logs, default ../log; "none" disables')
a = ap.parse_args()
if a.log and a.log.lower() != "none":
    LOG = Path(a.log).expanduser().resolve()
if a.log is None or a.log.lower() != "none":
    _lp = start_log(LOG, "probe_clinical")
    if _lp:
        print(f"log    {_lp}")
if a.out:
    OUT = Path(a.out).expanduser().resolve()
only = {x.strip() for x in a.only.split(",")} if a.only else None

pw = (os.environ.get(a.password_env, "") if a.password_env
      else getpass.getpass("NITRC password: "))
if not pw:
    sys.exit("ERROR: no password read")
S = requests.Session()
S.auth = HTTPBasicAuth(a.user, pw)
S.headers["Accept-Encoding"] = "gzip"


def g(url, tries=3, stream=False):
    """GET with retries; None on failure. Auth errors are not retried."""
    for i in range(tries):
        try:
            r = S.get(url, timeout=(30, 300), stream=stream)
            if r.status_code == 200:
                return r
            if r.status_code in (401, 403):
                return None
        except requests.RequestException:
            pass
        time.sleep(3 * (i + 1))
    return None


def lst(url):
    r = g(url)
    if r is None or r.text.lstrip().startswith("<"):
        return None
    return list(csv.DictReader(io.StringIO(r.text)))


print("authenticating...", end="", flush=True)
if g(f"{BASE}/data/JSESSION", tries=2) is None:
    sys.exit(" FAILED")
print(" ok\n")


def walk(acc, sid):
    """Return [(resource_label, filename, uri, size)] for one scan."""
    found = []
    res = lst(f"{BASE}/data/experiments/{acc}/scans/{sid}/resources?format=csv")
    for rs in res or []:
        lab = (rs.get("label") or "").strip()
        fls = lst(f"{BASE}/data/experiments/{acc}/scans/{sid}"
                  f"/resources/{lab}/files?format=csv")
        for fl in fls or []:
            uri = fl.get("URI") or ""
            nm = (fl.get("Name") or uri).split("/")[-1]
            if nm and uri:
                found.append((lab, nm, uri, int(fl.get("Size") or 0)))
    return found


grand, nfile, saved = 0, 0, 0
for box, acc in BOXES:
    scans = lst(f"{BASE}/data/experiments/{acc}/scans?format=csv") or []
    ids = [(s.get("ID") or "").strip() for s in scans]
    ids = [x for x in ids if x and (only is None or x in only)]
    print(f"{'='*80}\n{box}   {acc}   {len(ids)} scans"
          + (" (after --only)" if only else "") + f"\n{'='*80}")

    with ThreadPoolExecutor(max_workers=a.threads) as ex:
        for sid, files in zip(ids, ex.map(lambda x: walk(acc, x), ids)):
            tot = sum(f[3] for f in files)
            grand += tot
            nfile += len(files)
            print(f"\n  -- {sid}   {len(files)} files   {tot/1024:.0f} KB")
            if not files:
                print("       (empty, or listing failed)")
            for lab, nm, uri, sz in sorted(files, key=lambda x: x[1]):
                print(f"       {nm:60} {sz/1024:9.1f} KB")
                if a.get:
                    d = OUT / sid
                    d.mkdir(parents=True, exist_ok=True)
                    r = g(BASE + uri, stream=True)
                    if r:
                        tmp = d / (nm + ".part")
                        with open(tmp, "wb") as f:
                            for c in r.iter_content(1 << 20):
                                f.write(c)
                        r.close()
                        tmp.replace(d / nm)
                        saved += 1
    print()

print(f"{'='*80}")
print(f"{nfile} files   {grand/1048576:.1f} MB total")
if a.get:
    print(f"downloaded {saved} files to {OUT}")
else:
    print("add --get to download")
