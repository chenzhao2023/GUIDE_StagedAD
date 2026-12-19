"""Verify a finished OASIS-3 download before spending compute on it.

Checks what is on disk against cohort/pairs.csv and makes sure every NIfTI is
actually readable. Two minutes here beats a recon-all run that dies at hour six
on a truncated file.

WHAT IS CHECKED
---------------
Per session listed in the cohort:
  * directory exists and carries its .done marker
  * at least one *.nii.gz is present
  * the gzip stream opens and the NIfTI-1 header is valid (magic == 348)
  * dimensions are sane
  * MRI: 3D, with a .json sidecar
  * PET: a .json sidecar and a .tsv frame-timing table are present (PUP needs
    the frame timing), and the image shape is checked against the frame count
    the .tsv declares:
        4D with dim[4] == frames      normal dynamic series
        3D with 1 frame               static / already-summed PET -- usable,
                                      reported as a note
        3D with dim[3] == slices*N    frames stacked along z. The data is
                                      intact but has to be reshaped to 4D
                                      before PUP. Reported as a WARNING.
        anything else                 error

Notes and warnings do not make the run fail; only errors do.

Across the whole tree:
  * orphaned *.part files (an interrupted transfer)
  * directories on disk that the cohort no longer references

--deep additionally decompresses every file end to end to verify its gzip CRC.
That reads the full ~300 GB, so it takes as long as the disk allows; the default
header check catches truncation and corruption at the start of a file, which is
what an interrupted download actually produces.

USAGE
-----
  python3 verify_download.py --out /path/to/data
  python3 verify_download.py --out /path/to/data --deep
  python3 verify_download.py --out /path/to/data --fix

--fix removes the .done marker of every broken session, so the next
download_raw.py run re-fetches exactly those. It never deletes image data.

EXIT CODE
---------
0 when everything checks out, 1 otherwise -- usable in a shell chain:

  python3 verify_download.py --out DIR && sbatch run_freesurfer.sh
"""
import argparse
import csv
import glob
import gzip
import os
import struct
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "log"

NIFTI_HEADER = 348          # sizeof_hdr for NIfTI-1, used as the magic number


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


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): v for k, v in r.items()}
                for r in csv.DictReader(f)]


def nifti_shape(path, deep=False):
    """Return (shape_tuple, None) or (None, reason)."""
    try:
        with gzip.open(path, "rb") as g:
            head = g.read(NIFTI_HEADER + 4)
            if deep:
                while g.read(1 << 22):      # 4 MB at a time; raises on bad CRC
                    pass
    except (OSError, EOFError, gzip.BadGzipFile) as e:
        return None, f"unreadable ({type(e).__name__})"

    if len(head) < NIFTI_HEADER:
        return None, "truncated header"

    # sizeof_hdr is the first int32; its value tells us the endianness too
    little = struct.unpack("<i", head[:4])[0]
    big = struct.unpack(">i", head[:4])[0]
    if little == NIFTI_HEADER:
        end = "<"
    elif big == NIFTI_HEADER:
        end = ">"
    else:
        return None, f"not NIfTI-1 (sizeof_hdr={little})"

    dim = struct.unpack(end + "8h", head[40:56])
    ndim = dim[0]
    if not 1 <= ndim <= 7:
        return None, f"bad dim[0]={ndim}"
    shape = dim[1:ndim + 1]
    if min(shape) < 2:
        return None, f"degenerate shape {shape}"
    return shape, None


def n_frames(d):
    """Frame count declared by the BIDS *_pet.tsv, or None when unreadable."""
    tsv = sorted(d.glob("*.tsv"))
    if not tsv:
        return None
    try:
        lines = [l for l in tsv[0].read_text(encoding="utf-8",
                                             errors="ignore").splitlines()
                 if l.strip()]
    except OSError:
        return None
    return max(len(lines) - 1, 0) or None       # minus the header row


# A problem is PERMANENT when re-downloading cannot change it: the bytes on
# the server are what they are. Everything else is TRANSIENT and worth a retry.
PERMANENT_MARKERS = (
    "does not divide into",      # 3D shape vs declared frame count
    "frames stacked along z",    # frames in the third dimension
    "volumes but .tsv declares", # image and timing table disagree
    "expected 3D",               # MRI that is not 3D
)


def verdict(reason):
    return ("PERMANENT" if any(m in reason for m in PERMANENT_MARKERS)
            else "TRANSIENT")


def check_session(kind, out, name, deep):
    """Return (name, errors, warnings, notes). Only errors fail the run."""
    d = out / kind / name
    err, warn, note = [], [], []
    if not d.is_dir():
        return name, ["missing directory"], [], []
    if not (d / ".done").exists():
        err.append("no .done marker")

    nii = sorted(d.glob("*.nii.gz"))
    if not nii:
        err.append("no .nii.gz")
    if not list(d.glob("*.json")):
        err.append("no .json sidecar")

    frames = None
    if kind == "pet":
        if not list(d.glob("*.tsv")):
            err.append("no .tsv frame timing")
        else:
            frames = n_frames(d)

    for f in nii:
        shape, why = nifti_shape(f, deep)
        if why:
            err.append(f"{f.name}: {why}")
            continue
        ndim = len(shape)

        if kind == "mri":
            if ndim != 3:
                err.append(f"{f.name}: {ndim}D, expected 3D {shape}")
            continue

        # ---- PET: compare the shape against the declared frame count
        if ndim == 4:
            if frames and shape[3] != frames:
                warn.append(f"{f.name}: {shape[3]} volumes but .tsv declares "
                            f"{frames} frames")
        elif ndim == 3:
            if frames in (None, 1):
                note.append(f"{f.name}: static 3D PET {shape}"
                            + ("" if frames else " (frame count unknown)"))
            elif shape[2] % frames == 0:
                warn.append(f"{f.name}: frames stacked along z -- "
                            f"{shape[2]} = {shape[2]//frames} slices x "
                            f"{frames} frames; reshape to 4D before PUP")
            else:
                err.append(f"{f.name}: 3D {shape} does not divide into the "
                           f"{frames} frames the .tsv declares")
        else:
            err.append(f"{f.name}: {ndim}D {shape}")
    return name, err, warn, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="download directory, default ../oasis_raw")
    ap.add_argument("--cohort", default=None, metavar="PATH",
                    help="cohort file, default <out>/cohort/pairs.csv")
    ap.add_argument("--deep", action="store_true",
                    help="decompress every file fully to verify its CRC (slow)")
    ap.add_argument("--fix", action="store_true",
                    help="remove the .done marker of broken sessions so the "
                         "next download re-fetches them")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prune", action="store_true",
                    help="remove failing sessions from pairs.csv, recording "
                         "the reason in dropped.csv")
    ap.add_argument("--write-exclude", action="store_true",
                    help="write the flagged PET sessions to "
                         "<log>/exclude_pet_suggested.txt for review")
    ap.add_argument("--log", default=None, metavar="DIR",
                    help='run logs, default ../log; "none" disables')
    args = ap.parse_args()

    global LOG
    if args.log and args.log.lower() != "none":
        LOG = Path(args.log).expanduser().resolve()
    if args.log is None or args.log.lower() != "none":
        lp = start_log(LOG, "verify_download")
        if lp:
            print(f"log    {lp}")

    out = Path(args.out).expanduser().resolve() if args.out else ROOT / "oasis_raw"
    if not out.is_dir():
        sys.exit(f"ERROR: no such directory: {out}")

    cohort = (Path(args.cohort).expanduser().resolve() if args.cohort
              else out / "cohort" / "pairs.csv")
    if not cohort.exists():
        sys.exit(f"ERROR: cohort file not found: {cohort}\n"
                 f"  pass --cohort PATH, or run build_cohort.py first")

    rows = read_csv(cohort)
    pets = sorted({r["pet_id"] for r in rows if r.get("pet_id")})
    mris = sorted({r["mr_id"] for r in rows if r.get("mr_id")})

    print(f"target {out}")
    print(f"cohort {cohort}")
    print(f"  {len(rows)} pairs   PET {len(pets)}   MRI {len(mris)}")
    print(f"mode   {'deep (full CRC)' if args.deep else 'header check'}"
          f"   {args.threads} threads\n")

    errors, warnings, notes = {}, {}, {}
    for kind, names in (("pet", pets), ("mri", mris)):
        print(f"checking {len(names)} {kind} sessions...", end="", flush=True)
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            res = list(ex.map(lambda n: check_session(kind, out, n, args.deep),
                              names))
        errors[kind] = {n: e for n, e, w, t in res if e}
        warnings[kind] = {n: w for n, e, w, t in res if w}
        notes[kind] = {n: t for n, e, w, t in res if t}
        clean = len(names) - len(errors[kind]) - len(warnings[kind])
        print(f"  {clean} ok"
              + (f", {len(warnings[kind])} warning" if warnings[kind] else "")
              + (f", {len(errors[kind])} error" if errors[kind] else "")
              + (f", {len(notes[kind])} note" if notes[kind] else ""))

    # ---------------------------------------------------------------- extras
    parts = sorted(out.rglob("*.part"))
    extras = {}
    for kind, names in (("pet", pets), ("mri", mris)):
        d = out / kind
        if d.is_dir():
            on_disk = {p.name for p in d.iterdir() if p.is_dir()}
            extras[kind] = sorted(on_disk - set(names))

    # ---------------------------------------------------------------- report
    print()
    ok = True

    def dump(title, d, fatal):
        nonlocal ok
        for kind in ("pet", "mri"):
            bad = d[kind]
            if not bad:
                continue
            if fatal:
                ok = False
            print(f"=== {kind}: {len(bad)} session(s) -- {title} ===")
            reasons = Counter()
            for n, ws in sorted(bad.items()):
                print(f"  {n}")
                for w in ws:
                    print(f"      {w}")
                    reasons[w.split(":", 1)[-1].strip() if ":" in w else w] += 1
            top = dict(Counter({k.split(";")[0][:60]: v
                                for k, v in reasons.items()}).most_common(5))
            print(f"  -- {top}\n")

    dump("ERROR", errors, True)
    dump("WARNING: usable, but needs handling", warnings, False)
    dump("note", notes, False)

    if parts:
        ok = False
        print(f"=== {len(parts)} orphaned .part file(s) ===")
        for p in parts[:20]:
            print(f"  {p.relative_to(out)}  {p.stat().st_size/1048576:.1f} MB")
        if len(parts) > 20:
            print(f"  ... and {len(parts)-20} more")
        print("  These are interrupted transfers. Safe to delete:")
        print(f"    find {out} -name '*.part' -delete\n")

    for kind, names in extras.items():
        if names:
            print(f"=== {len(names)} {kind} director(ies) not in the cohort ===")
            for n in names[:20]:
                print(f"  {n}")
            if len(names) > 20:
                print(f"  ... and {len(names)-20} more")
            print("  Usually leftovers from sessions the cohort later excluded "
                  "(e.g. MR with no T1w). Safe to delete if you recognise them.\n")

    # ---------------------------------------------- verify_problems.txt
    # columns: kind, label, verdict, reason, severity. Severity is last so that
    # build_cohort.py, which reads only the first three, is unaffected.
    allprob = []
    for src, sev in ((errors, "ERROR"), (warnings, "WARNING"), (notes, "note")):
        for kind in ("pet", "mri"):
            for name, ws in src[kind].items():
                for w in ws:
                    allprob.append((kind, name, verdict(w), w, sev))
    perm = {(k, n) for k, n, v, _, _ in allprob if v == "PERMANENT"}
    if allprob:
        try:
            LOG.mkdir(parents=True, exist_ok=True)
            pf = LOG / "verify_problems.txt"
            with open(pf, "w", encoding="utf-8") as f:
                for k, n, v, w, sev in sorted(allprob):
                    f.write(f"{k}\t{n}\t{v}\t{w}\t{sev}\n")
            print(f"{len(allprob)} problem(s) recorded in {pf}")
            if perm:
                np_ = len({n for k, n in perm if k == "pet"})
                nm_ = len({n for k, n in perm if k == "mri"})
                print(f"  {len(perm)} PERMANENT ({np_} PET, {nm_} MRI) -- "
                      f"build_cohort.py will drop these on its next run")
            nt = len({(k, n) for k, n, v, _, sev in allprob
                      if v == "TRANSIENT" and sev != "note"})
            if nt:
                print(f"  {nt} TRANSIENT -- re-run with --fix, then "
                      f"download_raw.py")
            print()
        except OSError as e:
            print(f"could not write the problem list: {e}\n")

    # ------------------------------------------------------------- prune
    if args.prune:
        kill = {}
        for src in (errors, warnings):
            for kind in ("pet", "mri"):
                for name, ws in src[kind].items():
                    kill.setdefault((kind, name), []).extend(ws)
        bad_pet = {n for (k, n) in kill if k == "pet"}
        bad_mri = {n for (k, n) in kill if k == "mri"}

        keep, cut = [], []
        for r in rows:
            why = []
            if r.get("pet_id") in bad_pet:
                why += [f"PET {w}" for w in kill[("pet", r["pet_id"])]]
            if r.get("mr_id") in bad_mri:
                why += [f"MRI {w}" for w in kill[("mri", r["mr_id"])]]
            (cut if why else keep).append((r, "; ".join(why)))

        if not cut:
            print("--prune: nothing to remove; the cohort is already clean\n")
        else:
            cols = list(rows[0].keys())
            try:
                bak = cohort.with_suffix(cohort.suffix + ".bak")
                bak.write_text(cohort.read_text(encoding="utf-8"),
                               encoding="utf-8")
                with open(cohort, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, cols, extrasaction="ignore")
                    w.writeheader()
                    for r, _ in keep:
                        w.writerow(r)

                dpath = cohort.parent / "dropped.csv"
                existing, dcols = [], ["reason"] + cols
                if dpath.exists():
                    existing = read_csv(dpath)
                    if existing:
                        dcols = list(existing[0].keys())
                        for c in dcols:
                            pass
                with open(dpath, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, dcols, extrasaction="ignore")
                    w.writeheader()
                    for r in existing:
                        w.writerow(r)
                    for r, why in cut:
                        w.writerow({**r, "reason": f"verify_download: {why}"})
            except OSError as e:
                print(f"--prune: could not rewrite the cohort: {e}\n")
            else:
                mr_before = len({r["mr_id"] for r in rows if r.get("mr_id")})
                mr_after = len({r["mr_id"] for r, _ in keep if r.get("mr_id")})
                sub_after = len({r["subject"] for r, _ in keep if r.get("subject")})
                print(f"--prune: removed {len(cut)} pair(s) "
                      f"({len(bad_pet)} PET, {len(bad_mri)} MRI flagged)")
                for r, why in sorted(cut, key=lambda x: x[0].get("pet_id", "")):
                    print(f"      - {r.get('pet_id','?'):24} {why[:90]}")
                print(f"  cohort {len(rows)} -> {len(keep)} pairs   "
                      f"{sub_after} subjects   {mr_before} -> {mr_after} MR")
                print(f"  reasons appended to {dpath}")
                print(f"  previous cohort kept as {bak}\n")

    # ------------------------------------------------------- write-exclude
    if args.write_exclude:
        flagged = {}
        for src, tag in ((errors, "ERROR"), (warnings, "WARNING"), (notes, "note")):
            for name, ws in src["pet"].items():
                flagged.setdefault(name, []).extend(f"{tag}: {w}" for w in ws)
        if flagged:
            try:
                LOG.mkdir(parents=True, exist_ok=True)
                out_f = LOG / "exclude_pet_suggested.txt"
                with open(out_f, "w", encoding="utf-8") as f:
                    f.write("# PET sessions flagged by verify_download.py on "
                            f"{datetime.now():%Y-%m-%d %H:%M}.\n"
                            "# Review, then append the ones you want dropped to "
                            "lists/exclude_pet.txt\n"
                            "# and re-run build_cohort.py. Nothing here is "
                            "applied automatically.\n\n")
                    for name in sorted(flagged):
                        for w in flagged[name]:
                            f.write(f"# {w}\n")
                        f.write(f"{name}\n\n")
                print(f"--write-exclude: {len(flagged)} PET session(s) listed "
                      f"in {out_f}\n")
            except OSError as e:
                print(f"--write-exclude: could not write: {e}\n")
        else:
            print("--write-exclude: nothing flagged\n")

    # ----------------------------------------------------------------- fix
    if args.fix:
        n = 0
        for kind in ("pet", "mri"):
            for name, ws in errors[kind].items():
                # leave PERMANENT ones alone: re-downloading will not help, and
                # build_cohort.py drops them instead
                if all(verdict(w) == "PERMANENT" for w in ws):
                    continue
                m = out / kind / name / ".done"
                if m.exists():
                    m.unlink()
                    n += 1
        print(f"--fix: removed {n} .done marker(s) for TRANSIENT errors. "
              f"Re-run download_raw.py to re-fetch them. PERMANENT problems "
              f"are left alone -- build_cohort.py drops those.\n")

    # --------------------------------------------------------------- totals
    tot = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    nii = sum(1 for _ in out.rglob("*.nii.gz"))
    print("=" * 64)
    print(f"{nii} NIfTI files   {tot/2**30:.1f} GB on disk")
    nw = sum(len(v) for v in warnings.values())
    nn = sum(len(v) for v in notes.values())
    if ok:
        print("NO ERRORS"
              + (f"   ({nw} warning(s), {nn} note(s) above)" if nw or nn else ""))
    else:
        print("ERRORS FOUND -- see above")
        if not args.fix:
            print("  re-run with --fix to clear the .done markers of broken "
                  "sessions,\n  then re-run download_raw.py")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
