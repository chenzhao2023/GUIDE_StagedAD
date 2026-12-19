"""Build the FreeSurfer job list from the cohort: one recon-all job per MRI session.

Runs entirely offline. Reads cohort/pairs.csv and the NIfTI headers of the
downloaded T1w files, and writes two files next to pairs.csv:

  freesurfer_jobs.sh    one line per session:  job <mr_id> <T1w file> [<T1w file> ...]
                        Executed by run_freesurfer.sh, which defines `job`.
  freesurfer_runs.tsv   every T1w file of every session, used or not, with the reason

One job per mr_id, not per pair: one MRI serves several PET sessions, and the
FreeSurfer subject is named after the mr_id.

SUBSET
------
When cohort/freesurfer_subset.txt exists (written by select_cn_subset.py), only
the mr_ids listed there get a job. --subset none ignores it.

PET-MRI GAP
-----------
Only pairs with gap_days <= --max-gap (default 180) count, so an MRI gets a job
only when at least one PET lies within that window. pairs.csv itself keeps every
pair. --max-gap 0 means no limit.

RUN SELECTION
-------------
recon-all motion-corrects and averages all -i inputs, which requires them to
share one voxel grid. Per session:

  R0  multi-echo acquisitions: keep echo-1 only; the other echoes are the same
      acquisition, not an independent repeat to average
  R1  drop non-3D runs: any dimension < 100 voxels or any voxel > 1.5 mm
      (OASIS labels a few 2D 448x448x50 acq-hippocampus slabs as T1w)
  R2  group the remaining runs by (shape, voxel size)
  R3  keep the largest group; on a tie the finest voxel, then the lowest run number

  R4  a header without orientation (qform_code = sform_code = 0) makes FreeSurfer
      guess the axes, and SynthSeg then finds almost no white matter (8-17 cm3
      instead of ~350). Only the old 256x256x128, 1x1x1.25 mm protocol (148
      runs in OASIS-3) has this. Its orientation is PSL (axis 1 -> posterior,
      axis 2 -> superior, axis 3 -> left), established 2026-10-21 by rigid
      registration to a later, correctly labelled scan of the same subject:
      PSL beat PSR on correlation, gradient correlation and NMI in all 4
      subjects with such a scan, and the S/A axes were checked visually. These
      runs are used through a copy in mri_reoriented/<mr_id>/ whose header
      carries that orientation (image data untouched). A header without
      orientation from any other protocol is left out.

R1 removes runs, never sessions: every session with a 2D run also has a 3D one.
A session with no 3D run at all would be reported and left out of the job list.
"""

import argparse
import csv
import gzip
import os
import re
import struct
import sys
from collections import defaultdict
from datetime import datetime


STANDALONE = r"""
if ! declare -F job > /dev/null; then
    source /etc/profile.d/freesurfer.sh     # FreeSurfer 8.2.0
    source /opt/fs_gpu/env.sh               # SynthSeg/SynthMorph on the GPU, the rest on CPU
    export SUBJECTS_DIR={fs}
    job() {{
        local id=$1 a=() f; shift
        grep -qs 'finished without error' "$SUBJECTS_DIR/$id/scripts/recon-all.log" && return 0
        for f in "$@"; do a+=(-i "$f"); done
        recon-all -s "$id" "${{a[@]}}" -all -threads "${{THREADS:-8}}" -gpu
    }}
fi

"""


def nifti_grid(path):
    """(shape, voxel size) from a .nii/.nii.gz header, standard library only."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        hdr = f.read(540)
    for end in "<>":
        size = struct.unpack(end + "i", hdr[:4])[0]
        if size == 348:     # NIfTI-1
            dim = struct.unpack(end + "8h", hdr[40:56])
            pix = struct.unpack(end + "8f", hdr[76:108])
            break
        if size == 540:     # NIfTI-2
            dim = struct.unpack(end + "8q", hdr[16:80])
            pix = struct.unpack(end + "8d", hdr[104:168])
            break
    else:
        raise ValueError(f"not a NIfTI header: {path}")
    shape = tuple(int(x) for x in dim[1:4])
    vox = tuple(round(abs(float(x)), 2) for x in pix[1:4])
    return shape, vox


# (shape, voxel size) -> orientation for headers that carry none (R4)
KNOWN_ORIENTATION = {((256, 256, 128), (1.0, 1.0, 1.25)): "PSL"}
AXIS = {"R": (1, 0, 0), "L": (-1, 0, 0), "A": (0, 1, 0), "P": (0, -1, 0), "S": (0, 0, 1), "I": (0, 0, -1)}


def has_orientation(path):
    """False when a NIfTI-1 header has qform_code = sform_code = 0."""
    with gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb") as f:
        hdr = f.read(348)
    for end in "<>":
        if struct.unpack(end + "i", hdr[:4])[0] == 348:
            q, s = struct.unpack(end + "2h", hdr[252:256])
            return bool(q or s)
    return True                              # NIfTI-2: not used by OASIS-3


def write_reoriented(src, dst, code, vox):
    """Copy src to dst with an sform for orientation code (e.g. PSL), centred on 0."""
    with gzip.open(src, "rb") as f:
        data = bytearray(f.read())
    end = "<" if struct.unpack("<i", data[:4])[0] == 348 else ">"
    shape = struct.unpack(end + "8h", data[40:56])[1:4]
    cols = [[c * v for c in AXIS[ax]] for ax, v in zip(code, vox)]       # voxel axis -> RAS
    m = [[cols[j][i] for j in range(3)] for i in range(3)]
    t = [-sum(m[i][j] * (shape[j] - 1) / 2 for j in range(3)) for i in range(3)]
    struct.pack_into(end + "h", data, 254, 1)                               # sform_code = scanner
    for i, off in enumerate((280, 296, 312)):                               # srow_x, srow_y, srow_z
        struct.pack_into(end + "4f", data, off, *m[i], t[i])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with gzip.open(dst + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dst + ".tmp", dst)


def select_runs(files, fixed_dir):
    """Apply R0-R4. Returns ({file: (used, reason)}, grids, {file: path to give recon-all})."""
    out, grids, use = {}, {}, {}
    for f in files:
        shape, vox = grids[f] = nifti_grid(f)
        echo = re.search(r"_echo-(\d+)_", os.path.basename(f))
        if echo and int(echo.group(1)) != 1:
            out[f] = (False, "R0 extra echo")
        elif min(shape) < 100 or max(vox) > 1.5:
            out[f] = (False, "R1 non-3D")
        elif not has_orientation(f):
            code = KNOWN_ORIENTATION.get((shape, vox))
            if code is None:
                out[f] = (False, "R4 no orientation in header")
                continue
            dst = os.path.join(fixed_dir, os.path.basename(f))
            if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(f):
                write_reoriented(f, dst, code, vox)
            use[f] = dst
    groups = defaultdict(list)
    for f in files:
        if f not in out:
            groups[grids[f]].append(f)
    if not groups:
        return out, grids
    best = min(groups, key=lambda g: (-len(groups[g]), g[1][0] * g[1][1] * g[1][2],
                                      min(files.index(f) for f in groups[g])))
    for g, fs in groups.items():
        for f in fs:
            note = f"R4 no orientation in header, using {use[f]}" if f in use else ""
            out[f] = (True, note) if g == best else (False, "R3 different grid")
    return out, grids, use


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="/app/data/oasis_data/oasis_dl", metavar="DIR",
                    help="download root holding cohort/ and mri/ (default %(default)s)")
    ap.add_argument("--subset", default=None, metavar="FILE",
                    help="mr_ids to keep, one per line; default cohort/freesurfer_subset.txt "
                         "when it exists; 'none' = no subset")
    ap.add_argument("--max-gap", type=int, default=180, metavar="DAYS",
                    help="only pairs with gap_days <= DAYS; 0 = no limit (default %(default)s)")
    args = ap.parse_args()
    d = os.path.abspath(args.out)
    cohort = f"{d}/cohort/pairs.csv"
    if not os.path.exists(cohort):
        sys.exit(f"cohort file not found: {cohort}  (run build_cohort.py first)")

    with open(cohort, encoding="utf-8-sig") as fh:
        all_pairs = list(csv.DictReader(fh))
    pairs = [r for r in all_pairs if not args.max_gap or int(r["gap_days"]) <= args.max_gap]
    subset_path = args.subset or f"{d}/cohort/freesurfer_subset.txt"
    subset = None
    if args.subset != "none" and os.path.exists(subset_path):
        with open(subset_path) as fh:
            subset = {l.strip() for l in fh if l.strip() and not l.startswith("#")}
        pairs = [r for r in pairs if r["mr_id"] in subset]
    n_pet = defaultdict(int)
    for r in pairs:
        n_pet[r["mr_id"]] += 1
    ids = sorted(n_pet)

    jobs, rows, no_3d, missing, changed = [], [], [], [], []
    for mr_id in ids:
        sdir = f"{d}/mri/{mr_id}"
        files = sorted(os.path.join(sdir, f) for f in os.listdir(sdir)
                       if f.endswith("_T1w.nii.gz")) if os.path.isdir(sdir) else []
        if not files:
            missing.append(mr_id)
            continue
        sel, grids, use = select_runs(files, f"{d}/mri_reoriented/{mr_id}")
        used = [use.get(f, f) for f in files if sel[f][0]]
        if not used:
            no_3d.append(mr_id)
        else:
            jobs.append((mr_id, used))
        if len(used) != len(files):
            changed.append(mr_id)
        for f in files:
            shape, vox = grids[f]
            rows.append([mr_id, os.path.basename(f), "x".join(map(str, shape)),
                         "x".join(f"{v:g}" for v in vox), int(sel[f][0]), sel[f][1]])

    jobs_path = f"{d}/cohort/freesurfer_jobs.sh"
    # write next to the target and rename: run_freesurfer.sh may be reading it
    with open(jobs_path + ".tmp", "w") as fh:
        fh.write("#!/usr/bin/env bash\n")
        fh.write(f"# Generated by scripts/build_freesurfer_jobs.py from {cohort}\n")
        fh.write(f"# on {datetime.now():%Y-%m-%d %H:%M}. Do not edit; re-run the generator.\n")
        fh.write(f"# PET-MRI gap <= {args.max_gap or 'unlimited'} d"
                 + (f", subset {subset_path} ({len(subset)} MRI)" if subset is not None else "")
                 + f": {len(pairs)} of {len(all_pairs)} pairs.\n")
        fh.write(f"# {len(jobs)} sessions, {sum(len(u) for _, u in jobs)} T1w runs. "
                 "Run selection and exclusions: freesurfer_runs.tsv\n")
        fh.write("#\n# Normal use: scripts/run_freesurfer.sh reads the job lines and runs them in\n"
                 "# parallel with the GPU lock, resume and logs. Running this file directly\n"
                 "# processes the sessions one by one (THREADS=8 by default).\n")
        fh.write(STANDALONE.format(fs=os.path.join(os.path.dirname(d), "fs")))
        for mr_id, used in jobs:
            fh.write(f"job {mr_id} " + " ".join(used) + "\n")

    os.replace(jobs_path + ".tmp", jobs_path)

    runs_path = f"{d}/cohort/freesurfer_runs.tsv"
    with open(runs_path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["mr_id", "file", "shape", "voxel_mm", "used", "reason"])
        w.writerows(rows)

    n_runs = defaultdict(int)
    for _, used in jobs:
        n_runs[len(used)] += 1
    print(f"cohort      {len({r['mr_id'] for r in all_pairs})} MRI sessions in {cohort}")
    print(f"gap         <= {args.max_gap or 'unlimited'} d"
          + (f", subset {os.path.basename(subset_path)}" if subset is not None else "")
          + f": {len(pairs)} of {len(all_pairs)} pairs, {len(ids)} MRI sessions")
    print(f"jobs        {len(jobs)} sessions -> {jobs_path}")
    print(f"            runs per job: " + ", ".join(f"{k}:{v}" for k, v in sorted(n_runs.items())))
    print(f"runs        {sum(r[4] for r in rows)} used, {sum(1 - r[4] for r in rows)} dropped "
          f"(R0 extra echo {sum(r[5].startswith('R0') for r in rows)}, "
          f"R1 non-3D {sum(r[5].startswith('R1') for r in rows)}, "
          f"R3 different grid {sum(r[5].startswith('R3') for r in rows)}) -> {runs_path}")
    print(f"            {len(changed)} sessions lose at least one run")
    n_r4 = sum(r[4] == 1 and r[5].startswith("R4") for r in rows)
    if n_r4:
        print(f"            {n_r4} runs used through a reoriented copy in mri_reoriented/ (R4), "
              f"{sum(r[4] == 0 and r[5].startswith('R4') for r in rows)} left out")
    if no_3d:
        print(f"WARNING     {len(no_3d)} sessions have no 3D T1w and are left out: {' '.join(no_3d)}")
    if missing:
        print(f"WARNING     {len(missing)} sessions have no T1w files: {' '.join(missing)}")


if __name__ == "__main__":
    main()
