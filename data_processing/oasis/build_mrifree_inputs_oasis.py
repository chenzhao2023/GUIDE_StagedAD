"""Prepare OASIS-3 BIDS PET for the MRI-free PET pipeline (/app/data/MRI-Free_PET).

The MRI-free pipeline only reads ADNI raw downloads (I<id> folders with DICOM,
ECAT or HRRT files). OASIS-3 PET is already a 4D NIfTI with BIDS sidecars, so
this script replaces that input layer and leaves the pipeline code untouched:

  oasis_dl/pet/<label>/sub-*_pet.{nii.gz,json,tsv}
    -> check download, sidecars, tracer, decay correction, frame timing
    -> select the frames inside the tracer's window (AV45 50-70 min, PiB 40-60 min)
    -> split them into 3D frames
    -> mrifree_pet.inputs.motion_average (rigid to frame 0, duration-weighted mean)
    -> <out>/<label>/input_provenance.json  +  <out>/manifest_<TRACER>.csv
    -> mrifree_pet.pipeline.check on the manifest (no registration)

Registration and SUVR are then run by run_mrifree_batch.py.

Timing. Frame times in the OASIS-3 sidecars are relative to injection: the first
frame start equals ScanStart - InjectionStart, which is checked per session. When
a clock time is blank (mostly older ECAT HR+ PiB scans), a dynamic
acquisition whose first frame starts at 0 s is taken to start at injection, as in
the OASIS-3 PiB protocol, and is labelled protocol_assumed. Conflicting clocks are
skipped because it is unknown which clock is wrong.

PiB window. The pipeline's nominal PiB window is 50-70 min, but OASIS-3 PiB ends
at 60 min. The established 40-60 min PiB SUVR window is used instead. It has the
20-min length the pipeline checks for; the pipeline adds a
dicom_reported_window_outside_nominal_50_70 warning to these rows.

Run with the MRI-free environment: /app/data/MRI-Free_PET/.venv_local/bin/python
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

OASIS_ROOT = Path(__file__).resolve().parent.parent
MRIFREE_ROOT = Path('/app/data/MRI-Free_PET')
LABEL = re.compile(r'(OAS\d+)_(AV45|PIB)_d(\d+)')
CONFIGS = {'FBP': 'av45_raw_native_regional.json', 'PIB': 'pib_raw_native_regional.json'}
WINDOWS_MIN = {'FBP': None, 'PIB': (40., 60.)}   # None = the pipeline's own nominal window
EDGE_TOLERANCE_S = 10     # frame may start/end this far outside the window
TIMING_TOLERANCE_S = 60   # ScanStart - InjectionStart versus first frame start
AUDIT_FIELDS = ['label', 'tracer', 'status', 'reason', 'scanner', 'n_frames_total',
                'selected_frames', 'window_start_min', 'window_end_min', 'timing_verification', 'timing_check']


class Skip(Exception):
    """Session is not eligible; the message is the reason written to the audit."""


def read_exclusions(path):
    if not path or not Path(path).is_file():
        return set()
    labels = set()
    for line in Path(path).read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            labels.add(line)
    return labels


def one(folder, pattern):
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise Skip(f'expected one {pattern}, found {len(found)}')
    return found[0]


def clock_seconds(value):
    value = str(value).strip()
    for fmt in ('%H:%M:%S.%f', '%H:%M:%S'):
        try:
            t = datetime.strptime(value, fmt)
            return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6
        except ValueError:
            pass
    raise Skip(f'unreadable clock time: {value!r}')


def json_frame_table(meta):
    """OASIS-3 has two sidecar schemas; both nest the frame table differently."""
    for holder in (meta.get('Time', {}), meta.get('FrameTimes', {}), meta):
        table = holder.get('FrameTimes', holder) if isinstance(holder, dict) else None
        if isinstance(table, dict) and 'Values' in table and 'Labels' in table:
            labels = table['Labels']
            if 'frameStart' in labels and 'frameDuration' in labels:
                i, j = labels.index('frameStart'), labels.index('frameDuration')
                return [(float(v[i]), float(v[j])) for v in table['Values']]
    return None


def timing(meta, frames):
    """Return (timing_verification label, explanation) or raise Skip."""
    injection = str(meta.get('InjectionStart') or meta.get('InjectionTime') or meta.get('TimeZero') or '').strip()
    scan_start = str(meta.get('ScanStart') or meta.get('ScanStartTime') or '').strip()
    first = frames[0]['relative_start_seconds']
    if not injection or not scan_start:
        missing = ' and '.join(n for n, v in (('injection', injection), ('scan start', scan_start)) if not v)
        if first == 0 and len(frames) > 4:
            return 'protocol_assumed', (f'{missing} time not recorded; dynamic acquisition from 0 s '
                                        'assumed to start at injection (OASIS-3 protocol)')
        raise Skip(f'{missing} time missing and acquisition is not dynamic from 0 s')
    lag = clock_seconds(scan_start) - clock_seconds(injection)
    if abs(lag - first) > TIMING_TOLERANCE_S:
        raise Skip(f'ScanStart - InjectionStart = {lag:.0f} s but first frame starts at {first:.0f} s after injection')
    return 'dicom_reported_unvalidated', f'ScanStart-InjectionStart={lag:.0f}s matches first frame start'


def audit_session(folder):
    """Read and check one session without writing anything."""
    from mrifree_pet.tracers import canonical_tracer, nominal_window
    from mrifree_pet.raw_audit import acquisition_check

    match = LABEL.fullmatch(folder.name)
    if not match:
        raise Skip('folder name is not <OAS id>_<AV45|PIB>_d<days>')
    subject, folder_tracer, days = match.groups()
    if not (folder / '.done').exists():
        raise Skip('download not marked complete (.done missing)')
    nii, side, tsv = one(folder, '*_pet.nii.gz'), one(folder, '*_pet.json'), one(folder, '*_pet.tsv')
    bids = re.fullmatch(r'sub-(OAS\d+)_ses-d(\d+)_acq-([A-Za-z0-9]+)(?:_run-\d+)?_pet\.nii\.gz', nii.name)
    if not bids or bids.group(1) != subject or int(bids.group(2)) != int(days) or bids.group(3) != folder_tracer:
        raise Skip(f'BIDS file name does not match folder: {nii.name}')

    meta = json.loads(side.read_text())
    tracer = canonical_tracer(folder_tracer)
    declared = meta.get('Tracer.Name') or meta.get('TracerName')
    if declared and canonical_tracer(declared) != tracer:
        raise Skip(f'sidecar tracer {declared!r} conflicts with folder tracer {folder_tracer}')
    if str(meta.get('Modality', 'PT')).upper() not in ('PT', 'PET'):
        raise Skip(f'sidecar modality is {meta.get("Modality")!r}, not PT')
    if meta.get('Data.DecayCorrectionTime'):
        decay = f"decay corrected to {meta['Data.DecayCorrectionTime']}"
    elif str(meta.get('ImageDecayCorrected', '')).lower() == 'true':
        decay = f"decay corrected to {meta.get('ImageDecayCorrectionTime', 'unstated')}"
    else:
        raise Skip('decay correction not documented in sidecar')

    with tsv.open(newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if not rows:
        raise Skip('empty frame table')
    frames = [{'index': k, 'relative_start_seconds': float(r['Frame_Start']),
               'duration_seconds': float(r['Frame_duration'])} for k, r in enumerate(rows)]
    table = json_frame_table(meta)
    if table is not None:
        if len(table) != len(frames) or any(abs(a - f['relative_start_seconds']) > .5 or abs(b - f['duration_seconds']) > .5
                                            for (a, b), f in zip(table, frames)):
            raise Skip('frame times differ between .tsv and .json')
        frame_source = 'tsv, identical to json frame table'
    else:
        frame_source = 'tsv only; json has no frame table'
    timing_verification, timing_check = timing(meta, frames)

    pipeline_window = nominal_window(tracer)
    window = WINDOWS_MIN[tracer] or pipeline_window
    start, end = 60 * window[0], 60 * window[1]
    selected = [f for f in frames if f['relative_start_seconds'] >= start - EDGE_TOLERANCE_S
                and f['relative_start_seconds'] + f['duration_seconds'] <= end + EDGE_TOLERANCE_S]
    if not selected:
        raise Skip(f'no frame lies inside {window[0]:g}-{window[1]:g} min; acquisition covers '
                   f'{frames[0]["relative_start_seconds"] / 60:g}-'
                   f'{(frames[-1]["relative_start_seconds"] + frames[-1]["duration_seconds"]) / 60:g} min')
    try:
        acquisition_check(selected)   # the pipeline's own ~20 min contiguity check
    except Exception as exc:
        raise Skip(f'frames inside {window[0]:g}-{window[1]:g} min are incomplete: {exc}') from exc

    image = nib.load(nii)
    if image.ndim != 4 or image.shape[3] != len(frames):
        raise Skip(f'NIfTI shape {image.shape} does not match {len(frames)} frames in .tsv')
    if image.header.get_xyzt_units()[0] != 'mm':
        raise Skip('NIfTI spatial units are not mm')
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    if qc and sc and not np.allclose(q, s, atol=.01, rtol=0):
        raise Skip('NIfTI qform and sform disagree')

    return {
        'label': folder.name, 'subject_id': subject, 'session_id': f'd{days}', 'image_id': folder.name,
        'scan_date': '', 'tracer': tracer, 'source_tracer': folder_tracer,
        'nifti': str(nii), 'sidecar_json': str(side), 'frame_tsv': str(tsv), 'n_frames_total': len(frames),
        'frames': [{k: f[k] for k in ('relative_start_seconds', 'duration_seconds')} for f in selected],
        'selected_frame_indices': [f['index'] for f in selected],
        'window_start_min': selected[0]['relative_start_seconds'] / 60,
        'window_end_min': (selected[-1]['relative_start_seconds'] + selected[-1]['duration_seconds']) / 60,
        'protocol_window_min': list(window), 'pipeline_nominal_window_min': list(pipeline_window),
        'frame_time_source': frame_source, 'timing_verification': timing_verification,
        'timing_check': timing_check, 'decay_correction': decay,
        'scanner': f"{meta.get('Manufacturer', '')} {meta.get('ManufacturersModelName', '')}".strip(),
        'reconstruction': meta.get('Recon.MethodName') or meta.get('ReconMethodName') or '',
        'attenuation_correction': str(meta.get('AttenuationCorrection', '')).strip(),
        'source_units': meta.get('Unit') or meta.get('Units') or 'not stated in sidecar',
    }


def prepare_session(scan, case, keep_frames):
    """Split the selected frames, motion-correct and average them, write provenance."""
    from mrifree_pet.images import sha256, volume
    from mrifree_pet.inputs import motion_average

    try:
        case.mkdir(parents=True)
        image = nib.load(scan['nifti'])
        frame_dir = case / 'frames'
        frame_dir.mkdir()
        paths = []
        indices = scan['selected_frame_indices']
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise Skip(f'selected frames are not contiguous: {indices}')
        # One contiguous read: a .nii.gz is decompressed from the start for every slice taken.
        block = np.asarray(image.dataobj[..., indices[0]:indices[-1] + 1], dtype=np.float32)   # applies scl_slope/inter
        for i, k in enumerate(indices):
            data = block[..., i]
            if not np.isfinite(data).all():
                raise Skip(f'non-finite voxels in frame {k}')
            path = frame_dir / f'frame_{k:02d}.nii.gz'
            nib.save(volume(data, image.affine), path)
            paths.append(path)
        del block
        durations = [f['duration_seconds'] for f in scan['frames']]
        average, support, transforms = motion_average(paths, durations, case / 'motion')
        if not keep_frames:
            shutil.rmtree(frame_dir)
            for p in (case / 'motion').glob('*_frame_*.nii.gz'):   # aligned/coverage copies
                p.unlink()
        record = dict(scan)
        record.update(
            frame_count=len(scan['frames']), frame_policy='protocol', input_format='OASIS3_BIDS_NIFTI',
            resolution_status='native_unharmonized',
            source_file_sha256={p: sha256(Path(p)) for p in (scan['nifti'], scan['sidecar_json'], scan['frame_tsv'])},
            average_path=str(average), native_support_path=str(support),
            average_sha256=sha256(average), native_support_sha256=sha256(support),
            motion_transforms=transforms, intermediate_frames_kept=keep_frames,
            averaging='rigid alignment to first selected frame, then duration-weighted mean (mrifree_pet.inputs.motion_average)',
            smoothing='none; native resolution, not harmonized across scanners',
            prepared_by=str(Path(__file__).resolve()),
            prepared_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        (case / 'input_provenance.json').write_text(json.dumps(record, indent=2) + '\n')
        return record
    except BaseException:
        shutil.rmtree(case, ignore_errors=True)   # never leave a half-built session
        raise


def load_prepared(case):
    """Reuse a finished session only if its images still match the recorded hashes."""
    from mrifree_pet.images import sha256
    record = json.loads((case / 'input_provenance.json').read_text())
    # Image paths are taken from the case folder, so a manifest never depends on the working directory.
    record['average_path'] = str(case / 'motion' / Path(record['average_path']).name)
    record['native_support_path'] = str(case / 'motion' / Path(record['native_support_path']).name)
    if (sha256(Path(record['average_path'])) != record['average_sha256'] or
            sha256(Path(record['native_support_path'])) != record['native_support_sha256']):
        raise Skip(f'{case} changed since preparation; delete it to rebuild')
    return record


def manifest_row(record, case):
    window = record['protocol_window_min']
    return {
        'subject_id': record['subject_id'], 'session_id': record['session_id'], 'image_id': record['image_id'],
        'scan_date': record['scan_date'], 'tracer': record['tracer'],
        'processing_level': 'motion_corrected_average_native_resolution', 'resolution_mm': 'unknown',
        'resolution_status': 'native_unharmonized', 'window_start_min': f"{record['window_start_min']:g}",
        'window_end_min': f"{record['window_end_min']:g}",
        'nominal_window_start_min': f'{window[0]:g}', 'nominal_window_end_min': f'{window[1]:g}',
        'timing_verification': record['timing_verification'],
        'timing_source': 'OASIS-3 BIDS sidecar frame times relative to injection; ' + record['timing_check'],
        'frame_count': record['frame_count'], 'frame_policy': 'protocol', 'dropped_frame_count': 0,
        'source_units': record['source_units'], 'prepared_units': record['source_units'],
        'input_format': 'OASIS3_BIDS_NIFTI', 'native_input_status': 'bids_sidecars_checked',
        'orientation_status': 'NIfTI_header_affine', 'intensity_status': 'reconstructed_values_unchanged; ' + record['decay_correction'],
        'metadata_status': 'source_metadata_checked', 'metadata_warnings': '',
        'suvr_interpretation': 'research_suvr_unvalidated', 'metadata_group': '', 'sex': '', 'age': '',
        'source_description': f"OASIS-3 {record['source_tracer']} PET, {record['scanner']}",
        'pet_path': record['average_path'], 'native_support_path': record['native_support_path'],
        'input_preparation_provenance': str(case / 'input_provenance.json'),
    }


def audit_fields(record):
    return dict(scanner=record['scanner'], n_frames_total=record['n_frames_total'],
                selected_frames=len(record['frames']), window_start_min=f"{record['window_start_min']:g}",
                window_end_min=f"{record['window_end_min']:g}",
                timing_verification=record['timing_verification'], timing_check=record['timing_check'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pet-dir', type=Path, default=OASIS_ROOT / 'oasis_dl/pet')
    p.add_argument('--out', type=Path, required=True, help='prepared inputs, manifests and audit go here')
    p.add_argument('--pairs', type=Path, default=OASIS_ROOT / 'oasis_dl/cohort/pairs.csv',
                   help='cohort file; only PET listed in its pet_id column are processed')
    p.add_argument('--sessions', nargs='+', help='further restrict to these PET labels, e.g. OAS3XXXX_AV45_d1191')
    p.add_argument('--tracer', choices=['AV45', 'PIB'], help='only this tracer')
    p.add_argument('--exclude', type=Path, default=OASIS_ROOT / 'lists/exclude_pet.txt')
    p.add_argument('--mrifree', type=Path, default=MRIFREE_ROOT, help='MRI-free pipeline project root')
    p.add_argument('--workers', type=int, default=1, help='sessions prepared in parallel')
    p.add_argument('--check-only', action='store_true', help='audit sidecars only; no images written')
    p.add_argument('--keep-frames', action='store_true', help='keep split and aligned single frames')
    args = p.parse_args(argv)
    # Absolute paths: the pipeline resolves relative manifest paths against the manifest folder.
    for name in ('pet_dir', 'out', 'pairs', 'exclude', 'mrifree'):
        setattr(args, name, getattr(args, name).resolve())

    sys.path.insert(0, str(args.mrifree.resolve()))
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mrifree-mpl')
    from mrifree_pet.pipeline import check

    folders = sorted(d for d in args.pet_dir.iterdir() if d.is_dir() and LABEL.fullmatch(d.name))
    with args.pairs.open(newline='') as f:
        cohort = {r['pet_id'].strip() for r in csv.DictReader(f)}
    missing = cohort - {d.name for d in folders}
    if missing:
        p.error(f'{len(missing)} PET in {args.pairs} have no folder in {args.pet_dir}, e.g. {sorted(missing)[0]}')
    folders = [d for d in folders if d.name in cohort]
    if args.sessions:
        missing = set(args.sessions) - {d.name for d in folders}
        if missing:
            p.error('unknown sessions: ' + ', '.join(sorted(missing)))
        folders = [d for d in folders if d.name in set(args.sessions)]
    if args.tracer:
        folders = [d for d in folders if LABEL.fullmatch(d.name).group(2) == args.tracer]
    excluded = read_exclusions(args.exclude)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Audit every session (fast, sidecars and headers only).
    audit, records, todo = {}, {}, []
    for folder in folders:
        row = {'label': folder.name, 'tracer': LABEL.fullmatch(folder.name).group(2)}
        case = args.out / folder.name
        try:
            if folder.name in excluded:
                raise Skip(f'listed in {args.exclude.name}')
            if not args.check_only and (case / 'input_provenance.json').is_file():
                records[folder.name], row['status'] = load_prepared(case), 'reused'
            else:
                record = audit_session(folder)
                row['status'] = 'eligible'
                if not args.check_only:
                    if case.exists():
                        raise Skip(f'{case} exists without input_provenance.json (interrupted run); delete it to rebuild')
                    todo.append(record)
            row.update(audit_fields(records.get(folder.name) or record))
        except Skip as exc:
            row.update(status='skipped', reason=str(exc))
        audit[folder.name] = row
    print(f'audited {len(audit)} sessions: {len(todo)} to prepare, {len(records)} reused, '
          f'{sum(r["status"] == "skipped" for r in audit.values())} skipped', flush=True)

    # 2. Motion-correct and average the new sessions in parallel.
    crashed = []
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(prepare_session, r, args.out / r['label'], args.keep_frames): r['label'] for r in todo}
            for n, future in enumerate(as_completed(futures), 1):
                label = futures[future]
                try:
                    records[label] = future.result()
                    audit[label]['status'] = 'prepared'
                except BrokenProcessPool:
                    # A worker was killed (e.g. out of memory): not a property of the scan, so retry on rerun.
                    crashed.append(label)
                    shutil.rmtree(args.out / label, ignore_errors=True)
                    audit[label].update(status='skipped', reason='worker process killed; rerun to retry')
                except Exception as exc:
                    audit[label].update(status='skipped', reason=f'preparation failed: {type(exc).__name__}: {exc}')
                print(f"[{n}/{len(todo)}] {label}: {audit[label]['status']}"
                      f"{' - ' + audit[label]['reason'] if audit[label].get('reason') else ''}", flush=True)

    # 3. Audit table, one manifest per tracer, pipeline validation.
    with (args.out / 'audit.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit[k] for k in sorted(audit))
    summary = {'sessions': len(audit), 'audit_csv': str(args.out / 'audit.csv')}
    for status in ('eligible', 'prepared', 'reused', 'skipped'):
        summary[status] = sum(r['status'] == status for r in audit.values())
    by_tracer = {}
    for label in sorted(records):
        by_tracer.setdefault(records[label]['tracer'], []).append(manifest_row(records[label], args.out / label))
    for tracer, rows in by_tracer.items():
        manifest = args.out / f'manifest_{tracer}.csv'
        with manifest.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config = args.mrifree / 'configs' / CONFIGS[tracer]
        result = check(config, manifest)   # the pipeline's own manifest/provenance/hash validation
        summary[f'manifest_{tracer}'] = {'path': str(manifest), 'config': str(config),
                                         'scans_passing_pipeline_check': result['scans_checked']}
    print(json.dumps(summary, indent=2))
    if crashed:
        sys.exit(f'{len(crashed)} sessions not prepared because a worker process was killed '
                 '(often out of memory); rerun with fewer --workers to finish them')


if __name__ == '__main__':
    main()
