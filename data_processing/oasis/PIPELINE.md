# Runbook

What to type, in order. Background and rationale are in `README.md`.

Paths below are from a real deployment — substitute your own.

```bash
export D=/app/data/oasis_data/oasis_dl       # download target
cd /app/data/oasis_data/scripts
```

---

## Accounts

Everyone downloads with **their own** NITRC account. The account needs OASIS-3
access (granted after accepting the OASIS data use agreement); check it by
logging in to https://www.nitrc.org/ir in a browser and opening the OASIS3
project. Do not share accounts or passwords.

Set your username once per shell. Every command below uses it:

```bash
export NITRC_USER=<your NITRC username>
```

The password never appears in a command: the scripts prompt for it, or read it
from the `NITRC_PW` environment variable (step 4).

---

## 1. Install

```bash
python3 -m pip install --user requests
df -h /app/data/oasis_data                       # need ~310 GB, plus ~300 GB for fs/
dnf install -y tmux                              # or: apt install tmux
cd /app/data/oasis_data/scripts                  # every step below runs from here
```

Needs a NITRC account with OASIS-3 access (see Accounts), and Python 3.8+.
The scripts and the session inventories (`lists/pet_sessions.csv`,
`lists/mr_sessions.csv`) are already in `/app/data/oasis_data`; nothing else
has to be fetched or unpacked.

---

## 2. Build the cohort

```bash
python3 build_cohort.py --out $D/cohort
```

Check the last line points at the real `$D/cohort`, not a placeholder.

---

## 3. Probe

```bash
python3 download_raw.py $NITRC_USER --out $D --probe 3
```

Asks for your password, then confirms credentials, paths and disk. Writes nothing.

---

## 4. Download, verify, final cohort

One command runs the whole loop: build the cohort, download, retry failed
transfers once, verify (`--fix`) and re-download what it flags once, exclude
what is still broken, rebuild the cohort, and repeat until a round changes
nothing (usually two rounds).

Run these as three separate commands; a pasted block gets eaten by `read`:

```bash
read -s NITRC_PW
```

```bash
export NITRC_PW; echo "length ${#NITRC_PW}"
```

```bash
setsid nohup python3 -u run_download.py $NITRC_USER --password-env NITRC_PW --out $D --threads 6 > /dev/null 2>&1 & disown
```

Then `tail -f /app/data/oasis_data/log/run_download.log`. The first full run
takes about 3.5 hours and ~305 GB; later runs fetch only what is missing.
Each step also keeps its own log (`download_raw.log`, `verify_download.log`,
`build_cohort.log`) in the same directory.

**Prefer tmux?** `tmux new -s dl`, the same three commands without
`setsid nohup` and `> /dev/null 2>&1 & disown`, then detach with `Ctrl+B`,
release, `D`. Return: `tmux attach -t dl`.

What it writes:


| File                           | Content                                                                                                              |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| `$D/cohort/pairs.csv`          | the final cohort                                                                                                     |
| `$D/cohort/pair_changes.csv`   | every PET that, compared to a cohort built with no exclusions, was removed or paired to another MRI, with the reason |
| `log/excluded_sessions.tsv`    | every excluded session: reason, which step found it, permanent or not                                                |
| `$D/cohort/freesurfer_jobs.sh` | the FreeSurfer job list, refreshed from the final cohort                                                             |

How exclusions work:

- An unusable MR session is excluded and its PET re-paired to the subject's
  next-nearest MRI, which the next round downloads. A PET leaves the cohort
  only when its own data is unusable, or its subject has no usable MRI left.
- `permanent=1` (MR without T1w, PET whose image and frame-timing table
  disagree, MRI that is not 3D) stays excluded. `permanent=0` (still broken
  after one retry) is retried on the next run.
- Curated lists `lists/exclude_pet.txt` and `lists/exclude_mr.txt`, one label
  per line, are honoured. `exclude_pet.txt` holds the 9 PET of the 6 subjects
  with no clinical diagnosis (no CN/MCI/AD visit in UDSd1).
- Re-pairing can land far from the PET date (2026-10 run: median 1020 d for
  the 8 re-paired PET). `gap_days` is in `pairs.csv`; filter at analysis time.

`python3 run_download.py --offline` rebuilds the cohort and the report from
what is already on disk, without logging in.

---

## 5. Delete images no longer in the cohort

```bash
python3 - <<'EOF'
import csv, shutil, os
D = os.environ["D"]
rows = list(csv.DictReader(open(f"{D}/cohort/pairs.csv", encoding="utf-8-sig")))
keep = {"pet": {r["pet_id"] for r in rows}, "mri": {r["mr_id"] for r in rows}}
freed = 0
for kind in ("pet", "mri"):
    for d in sorted(os.listdir(f"{D}/{kind}")):
        if d in keep[kind]:
            continue
        p = f"{D}/{kind}/{d}"
        freed += sum(os.path.getsize(os.path.join(r, f))
                     for r, _, fs in os.walk(p) for f in fs)
        shutil.rmtree(p)
        print(f"  removed {kind}/{d}")
print(f"\nfreed {freed/2**30:.1f} GB")
EOF
```

Only deletes directories absent from `pairs.csv`. FreeSurfer output in `fs/`
is not touched.

---

## 6. Clinical tables

```bash
python3 probe_clinical.py $NITRC_USER --get --threads 2 --out $D/clinical \
  --only dictionaries,demo,UDSa1,UDSb4,UDSb5,UDSb6,UDSd1,pychometrics
```

A few tens of MB. Drop `--get` to list without downloading.

Then align the tables to the cohort, one row per pair (details, the meaning of
each source file and the missing-value rules are in `README.md`, Clinical data):

```bash
python3 build_clinical.py          # -> $D/cohort/clinical.csv, clinical_columns.csv
```

---

## Done

```
$D/
├── cohort/pairs.csv     1995 pairs, 1046 subjects
├── pet/                 2004 sessions   *_pet.nii.gz .json .tsv
├── mri/                 1925 sessions   *_T1w.nii.gz .json
├── clinical/            CDR, diagnosis, MMSE, demographics
└── lists/               index_raw_pet.csv  index_raw_mri.csv
                         ≈ 302 GB
```

Logs and audit trail in `/app/data/oasis_data/log/`.

---

## Next: FreeSurfer

FreeSurfer **8.2.0**, installed at `/usr/local/freesurfer/8.2.0-1` and set as the
default in new shells. `recon-all -version` must print
`freesurfer-linux-rocky9_x86_64-8.2.0-20260314-d932c45`. Every session goes
through this one version; 8.x output differs from 7.x, so never mix them.
(7.4.1 is still at `/opt/freesurfer`, only for reproducing old results.)

No preprocessing. `recon-all -all` conforms, motion-corrects, averages runs,
bias-corrects and skull-strips on its own; doing any of it first makes the
result worse.

### Run

Three scripts, all in `scripts/`:

0. `select_cn_subset.py --cn 400` picks what to process: every MCI and AD MRI,
   plus 400 CN subjects with one MRI each. Diagnosis per
   MRI follows `data/data_processing_mri_pet_oasis.ipynb` (UDSd1:
   DEMENTED/PROBAD/POSSAD -> AD, any MCI flag -> MCI, NORMCOG -> CN, nearest
   labelled visit). CN subjects already finished or running in `fs/` count
   first; the rest come in a fixed random order (seed 42), so a larger `--cn`
   later only adds subjects. Writes `cohort/freesurfer_subset.txt`,
   `cohort/cn_selection.csv` (who and why) and `cohort/pairs_dx.csv` (every
   pair with its diagnosis). 2026-10-21: 400 CN + 64 MCI + 203 AD = 667 MRI.
   Subjects with no CN/MCI/AD visit at all (6 subjects, 9 pairs) are not in
   the cohort: they are listed in `lists/exclude_pet.txt` (see step 4).
1. `build_freesurfer_jobs.py` turns `cohort/pairs.csv` into the job list
   `cohort/freesurfer_jobs.sh`: one recon-all job per `mr_id`, with the T1w
   files to use. Only pairs with a PET-MRI gap of at most 180 days count
   (`--max-gap`, default 180, `0` = no limit), which leaves 1824 of 1925 MRI;
   `pairs.csv` itself keeps every pair. When `cohort/freesurfer_subset.txt`
   exists only those MRI get a job (`--subset none` ignores it). Step 4
   already runs it; run it by hand after step 0, after editing `pairs.csv`, or
   to change the window.
2. `run_freesurfer.sh` runs that list.

```bash
python3 select_cn_subset.py --cn 400           # which MRI to process
python3 build_freesurfer_jobs.py --out $D      # job list from pairs.csv + subset
setsid nohup ./run_freesurfer.sh -j 8 -t 3 > /dev/null 2>&1 < /dev/null & disown
```

`-j 8 -t 3` (8 sessions at once, 3 threads each, SynthSeg and SynthMorph on
the GPU) is the default, so plain `./run_freesurfer.sh` does the same.
`setsid nohup ... & disown` keeps it running after you log out. Add `-u 06:00` to stop launching new sessions
in time for the batch to end around 06:00, judged from the median session
time measured so far. `-n N` starts at most N sessions (for a test).

Run selection, written to `cohort/freesurfer_runs.tsv` (every T1w file, used
or not, with the reason). Runs that recon-all cannot average are left out:
extra echoes of a multi-echo scan, 2D `acq-hippocampus` slabs, and runs on a
different voxel grid (the largest group wins, then the finest voxel).

Runs of the old 256x256x128, 1x1x1.25 mm protocol (148 runs, 47 sessions in
OASIS-3) have **no orientation in their NIfTI header** (`qform_code` =
`sform_code` = 0). FreeSurfer then guesses all three axes wrong, SynthSeg
finds 8 to 17 cm3 of white matter instead of ~400, and recon-all stops at
`mri_cc: no WM voxels found`. Their true orientation is **PSL**, established
by registering them to later, correctly labelled scans of the same subjects
(PSL beat PSR on every measure in all 4 subjects that have one). The job list
therefore uses copies in `$D/mri_reoriented/<mr_id>/` with that orientation in
the header and the image data unchanged; the raw downloads stay as they are.
With the fix SynthSeg finds 400 cm3 of white matter on OAS3XXXX_MR_d1119.

What `run_freesurfer.sh` does with each session:

- `fs/<mr_id>/scripts/recon-all.log` says `finished without error`: skipped.
  So re-running the same command resumes; nothing is processed twice.
- an output directory exists but did not finish (interrupted, failed): it is
  deleted and the session redone from scratch.
- otherwise: `recon-all -s <mr_id> -i <run> [-i <run> ...] -all -threads 3 -gpu`.
- SynthSeg ran out of GPU memory (`ResourceExhaustedError`, about 1 session in
  40): deleted and started over once, right away.

### Watch, stop, resume

All logs are in `log/freesurfer_log/`:


| File                               | Content                                                                                                       |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `batch_progress.tsv`               | one line per session: start, wall time, CPU time, peak memory, number of runs,`ok`/`fail`, `device` (cpu/gpu) |
| `batch.log`                        | start, done, FAIL, guard messages                                                                             |
| `failed.txt`, `failed/<mr_id>.out` | failed sessions and their recon-all output; the next run redoes them                                          |
| `resources_<tag>.tsv`              | CPU, RAM, swap, GPU memory every 5 s                                                                          |

```bash
tail -f /app/data/oasis_data/log/freesurfer_log/batch.log            # live
grep -c 'finished without error' /app/data/oasis_data/fs/*/scripts/recon-all.log | grep -c ':1$'   # sessions done
touch /app/data/oasis_data/log/freesurfer_log/STOP                    # pause after the running ones
```

To resume after a pause, delete `STOP` and start the same command again.

Two guards write `STOP` themselves, so the batch stops cleanly instead of
breaking the machine: the **memory guard** (less than 1.5 GB RAM available, or less than
1.5 GB swap left, i.e. OOM ahead) and the **disk guard** (less than 30 GB free
on the `fs/` disk). Swap rising by a few GB is normal: each CPU SynthSeg makes
the kernel page out about 4 GB of idle memory for half a minute.

Which steps wait for `/opt/fs_gpu/gpu.lock` depends on the mode; see GPU and
CPU below. `STOP` holds the reason; fix that, delete `STOP`, start again.

Name the subject after the directory: `mr_id` is the key that ties `pairs.csv`,
the downloaded MRI and the FreeSurfer output together. Sessions with two `run-`
files get both as `-i`; recon-all motion-corrects and averages them into one
output, which is what the repeat acquisition was for.

### GPU (default) and CPU (`-C`)

By default SynthSeg and SynthMorph run on the GPU (CUDA 11.8 / cuDNN 8.6 for
FreeSurfer's TensorFlow, in `/opt/fs_gpu`); everything else runs on the CPU.
The wrappers in `/opt/fs_gpu/bin` let one session at a time into SynthSeg,
SynthMorph and SynthStrip via `/opt/fs_gpu/gpu.lock`: SynthSeg alone takes
22.5 GB of the 24 GB card. Keep the GPU free of other jobs while a batch runs.

`-C` keeps the GPU free and runs everything on the CPU. CPU SynthSeg needs
23 GB of RAM, so use `-C -j 3 -t 8`; in this mode `mri_ca_register`,
`mri_warp_convert` and `mri_sclimbic_seg` also wait for the lock, since one of
them next to a CPU SynthSeg once filled RAM and all 8 GB of swap.

The two modes give practically the same result. On the same `orig.mgz`
(OAS3XXXX_MR_d0757), SynthSeg on GPU and on CPU differed in 1 of 1.27 million
brain voxels, with identical hippocampus, amygdala and ventricle volumes; the
SynthMorph affine (which sets eTIV) differed from the 7th significant digit.
`batch_progress.tsv` records the mode of every session in its `device` column.

### Resources

i7-13700 (24 threads), 31 GB RAM, RTX 4090 (24 GB).


|                       | GPU,`-j 8 -t 3` (default)                                                                                                                                 | CPU,`-C -j 3 -t 8`                                                                                |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| wall time per session | median 75 min (40 sessions, 2026-10-19/20)                                                                                                                | 34 to 44 min (6 sessions, 2026-10-20)                                                             |
| throughput            | **6.7 sessions/h**, about 4 days for the 667 jobs                                                                                                         | about 4.5 sessions/h, about 6 days                                                                |
| CPU per session       | 107 CPU-minutes                                                                                                                                           | about 100 CPU-minutes                                                                             |
| memory                | 7.7 GB per session at most; 21.8 GB for the machine, no swap                                                                                              | 23 GB during SynthSeg; the machine runs at 27 to 30 GB with ~4 GB paged to swap for half a minute |
| GPU memory            | 22.5 GB during SynthSeg, one session at a time                                                                                                            | none                                                                                              |
| disk                  | 431 MB per session on average (388 to 488 MB over 41 sessions), of which`mri/transforms/synthmorph.1.0mm.1.0mm/` is 179 MB; about 290 GB for the 667 jobs | same                                                                                              |

Keep `JOBS x THREADS <= 24`. Most recon-all steps are single-threaded, so
more sessions with fewer threads each beats fewer sessions with many threads.
`-j 8 -t 8` (64 threads on 24) made OpenMP threads spin and `mri_em_register`
cost 4 to 10 times its CPU time; the script now sets `OMP_WAIT_POLICY=PASSIVE`.

### Output

```
fs/
├── fsaverage -> /usr/local/freesurfer/8.2.0-1/subjects/fsaverage
└── <mr_id>/
    ├── mri/       volumes (.mgz): orig, brainmask, aseg, aparc+aseg, wmparc,
    │              synthseg.rca, synthstrip, entowm, vsinus, mca-dura
    │   └── transforms/   talairach.xfm, SynthMorph warp to MNI152 (keep)
    ├── surf/      lh/rh white, pial, thickness, area, sphere.reg
    ├── label/     lh/rh aparc annotations, BA_exvivo labels
    ├── stats/     aseg.stats (45 structures, eTIV and sTIV), lh/rh.aparc*.stats,
    │              wmparc.stats, synthseg.vol.csv, entowm.stats, vsinus.stats
    └── scripts/   recon-all.log, build-stamp.txt (the version that made it)
```

`fsaverage` is a symlink recon-all creates on its first run; surface
registration and the BA labels need it. Leave it in place.

`gtmseg` (the PET partial-volume segmentation, `gtmseg.mgz`) is not part of
recon-all; run it separately per session before PET processing.

---

# Re-running

Every script is idempotent. Re-running the download transfers nothing when
everything is already present:

```
ok 0   skipped 3929   failed 0
```


| Situation                                  | Do this                                                         |
| ------------------------------------------ | --------------------------------------------------------------- |
| interrupted                                | re-run`run_download.py` (step 4)                                |
| a file looks wrong                         | re-run`run_download.py`: it verifies and re-downloads           |
| an excluded session should get another try | delete its line from`log/excluded_sessions.tsv`, re-run step 4  |
| widening the gap window                    | nothing —`gap_days` is in `pairs.csv`, filter at analysis time |
| OASIS published new sessions               | refresh`lists/*.csv`, then run steps 2 to 4                     |
| start over                                 | `rm -rf $D` (310 GB, 3.5 h)                                     |

Do **not** change `--out` mid-project: `.done` markers live under it, so a new
target re-downloads everything. Move the directory instead.

---

# Troubleshooting


| Symptom                                        | Fix                                                                                                                                                 |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `authenticating... FAILED`                     | wrong credentials, or your account has no OASIS-3 access yet (see Accounts)                                                                         |
| `environment variable X is empty`              | `read -s` ate the next pasted line; run the three commands separately and check `${#NITRC_PW}`                                                      |
| `NITRC username required`                      | `export NITRC_USER=<your NITRC username>` in this shell (see Accounts)                                                                              |
| `cohort file not found`                        | run`build_cohort.py` first                                                                                                                          |
| cohort count unchanged after a rebuild         | `build_cohort.py` wrote elsewhere — its last line prints where; match it to `--out`                                                                |
| `can't open file '/app/scripts/...'`           | wrong directory:`cd /app/data/oasis_data/scripts`                                                                                                   |
| a directory literally named`/path/to/data`     | placeholders got pasted verbatim;`rm -rf /path/to`                                                                                                  |
| `^BD` printed literally                        | not inside tmux; run`tmux new -s dl` first                                                                                                          |
| process gone after reconnecting                | it was in the foreground; use tmux or`setsid nohup ... & disown`                                                                                    |
| progress frozen                                | normal for 3–8 minutes; check`find $D -name '*.part'`                                                                                              |
| `no space left on device`                      | need ~310 GB                                                                                                                                        |
| `FAIL mri <id> no T1w scan`                    | expected for a handful;`run_download.py` excludes the MR and re-pairs its PET                                                                       |
| recon-all killed, or machine stuck in swap     | recon-all started outside`run_freesurfer.sh` (no lock around SynthSeg), more than 3 sessions with `-C`, or `JOBS x THREADS` > 24                    |
| `memory guard ... created STOP` in `batch.log` | RAM ran short; lower`-j`, delete `log/freesurfer_log/STOP`, re-run                                                                                  |
| `disk guard ... created STOP` in `batch.log`   | under 30 GB free on the`fs/` disk; free space, delete `STOP`, re-run                                                                                |
| `remove .../STOP first` when starting          | a previous pause or guard left`STOP`; read it (`cat`), then delete it                                                                               |
| SynthSeg`ResourceExhaustedError`               | the GPU ran out of memory (about 1 session in 40); the session is retried once right away. Repeated failures mean another job is using the card     |
| `mri_cc: no WM voxels found with norm > 40`    | the input had a wrong or missing orientation, so SynthSeg failed; check`mri_info` (Orientation `???`) and the R4 rule in `build_freesurfer_jobs.py` |
| `recon-all -version` prints 7.4.1              | old shell; open a new one or`source /etc/profile.d/freesurfer.sh`                                                                                   |
