"""Prepare NACC (SCAN) amyloid PET for the MRI-free PET pipeline (/app/data/MRI-Free_PET).

Input: LONI raw downloads, one folder of single-frame DICOM slices per PET image id
(nacc_dl/NACC_PET/I<id>/), and the PET-MRI pair list (one row per pair; PET de-duplicated
by pet_image_id). Tracers: PiB, florbetaben (FBB) and florbetapir (FBP/AV45); the template
is chosen per tracer from the series description, as in the pipeline.

The pipeline's own code is used wherever it fits, and none of its files are changed:

* discovery and metadata checks: mrifree_pet.inputs.discover (pair-list schema; the pair
  list is written once to <out>/nacc_pet_metadata.csv in that schema);
* DICOM header audit, frame grouping, geometry, units and decay rules:
  mrifree_pet.raw_audit.audit_dicom;
* conversion of each frame: mrifree_pet.native_pet.stack_verified_dicom (pydicom slice
  stack with per-slice rescaling and LPS-to-RAS geometry; agrees with dcm2niix to within
  float rounding on NACC data, and the bundled dcm2niix is not executable here);
* motion correction and averaging: mrifree_pet.inputs.motion_average;
* final 20-minute check and manifest validation: raw_audit.acquisition_check and
  pipeline.check.

Two pipeline rules are relaxed for NACC, only while this script runs:

1. Window selection. The pipeline requires the whole series to be about 20 minutes.
   Many NACC series are longer (5 or 6 x 5 min, or dynamic from injection). The audit is
   run with a contiguity-only frame check, then the contiguous ~20-minute block of frames
   whose start (relative to the DICOM injection time) is closest to the tracer's nominal
   window start (FBB 90 min, PiB and FBP 50 min) is selected, and the pipeline's original
   acquisition_check is applied to that block. Blocks starting more than 11 minutes (10
   minutes plus 1 for clock rounding) from the nominal start are not used; most of those
   have clocks 12 or 24 hours apart or were acquired outside the late phase. Series without an injection time are used only if the
   whole series is already ~20 minutes (timing then protocol_assumed, as in the pipeline).
2. Scatter-correction code. The pipeline requires the DICOM CorrectedImage code 'SCAT';
   Siemens mMR reconstructions record 3D scatter correction as '3SCAT'. '3SCAT' is
   accepted as scatter correction and recorded in the provenance.

Outputs (<out>, e.g. mrifree_pet/prepared):
  <label>/input_provenance.json, <label>/motion/{pet_average,native_support}.nii.gz
  audit.csv                     one row per PET: prepared / reused / skipped and why
  manifest_<TRACER>.csv         one per tracer, validated with pipeline.check
  nacc_pet_metadata.csv         the pair list in the pipeline's pair-list schema

Then run registration and SUVR with /app/data/oasis_data/scripts/run_mrifree_batch.py.
Run with /app/data/MRI-Free_PET/.venv_local/bin/python.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timedelta, timezone
from pathlib import Path

NACC_ROOT = Path(__file__).resolve().parent.parent
MRIFREE_ROOT = Path('/app/data/MRI-Free_PET')
PAIRS = NACC_ROOT / 'nacc_dl/cohort/NACC_amyloid_PET_MRI_pairs_within_180_days_downsamling 1.csv'
CONFIGS = {'FBP': 'av45_raw_native_regional.json', 'FBB': 'fbb_raw_native_regional.json',
           'PIB': 'pib_raw_native_regional.json'}
NOMINAL_START_MIN = {'FBP': 50., 'PIB': 50., 'FBB': 90.}
MAX_WINDOW_SHIFT_MIN = 11.   # 10 min plus 1 min for clock rounding
SCATTER_ALIASES = ('3SCAT',)
AUDIT_FIELDS = ['label', 'tracer', 'status', 'reason', 'scanner', 'reconstruction', 'n_frames_total',
                'selected_frames', 'window_start_min', 'window_end_min', 'window_shift_min',
                'timing_verification', 'corrected_image', 'scatter_code_alias']


class Skip(Exception):
    """PET not eligible; the reason goes to audit.csv."""


# ---------------------------------------------------------------- pipeline access

def pipeline(mrifree):
    if str(mrifree) not in sys.path:
        sys.path.insert(0, str(mrifree))
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mrifree-mpl')
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = '1'
    warnings.filterwarnings('ignore', message='Invalid value for VR UI.*', category=UserWarning)


def relaxed_audit():
    """Install the two NACC relaxations (see module docstring) in this process.

    Returns the pipeline's original acquisition_check, applied later to the selected block.
    """
    import pydicom
    from mrifree_pet import raw_audit
    if not getattr(raw_audit, '_nacc_relaxed', False):
        original_check = raw_audit.acquisition_check
        original_read = pydicom.dcmread

        def contiguity_only(frames):
            durations = [f['duration_seconds'] for f in frames]
            if not durations or any(d is None or d <= 0 for d in durations):
                raise raw_audit.PipelineError('Missing/nonpositive PET frame duration')
            for a, b in zip(frames, frames[1:]):
                gap = b['relative_start_seconds'] - a['relative_start_seconds'] - a['duration_seconds']
                if gap < -2 or gap > 10:
                    raise raw_audit.PipelineError(f'Incomplete/overlapping PET acquisition: frame gap {gap:.3f} seconds')

        def dcmread(*args, **kwargs):
            d = original_read(*args, **kwargs)
            codes = d.get('CorrectedImage')
            if codes is not None:
                codes = [codes] if isinstance(codes, str) else list(codes)
                if 'SCAT' not in codes and any(c in codes for c in SCATTER_ALIASES):
                    d.CorrectedImage = codes + ['SCAT']
            return d

        raw_audit._nacc_original_check = original_check
        raw_audit._nacc_original_read = original_read
        raw_audit.acquisition_check = contiguity_only
        pydicom.dcmread = dcmread
        raw_audit._nacc_relaxed = True
    return raw_audit._nacc_original_check


# ---------------------------------------------------------------- audit of one PET

def header_info(first_file):
    """Facts from one slice header, read without the relaxations."""
    import pydicom
    from mrifree_pet import raw_audit
    from mrifree_pet.inputs import dicom_datetime
    read = getattr(raw_audit, '_nacc_original_read', pydicom.dcmread)   # without the 3SCAT alias
    d = read(first_file, stop_before_pixels=True)
    codes = d.get('CorrectedImage', [])
    codes = [codes] if isinstance(codes, str) else [str(c) for c in codes]
    injection = None
    seq = d.get('RadiopharmaceuticalInformationSequence', [])
    if len(seq) == 1 and seq[0].get('RadiopharmaceuticalStartTime'):
        injection = dicom_datetime(d.get('AcquisitionDate', d.get('StudyDate', '')), seq[0].RadiopharmaceuticalStartTime)
    return {'scanner': f"{d.get('Manufacturer', '')} {d.get('ManufacturerModelName', '')}".strip(),
            'reconstruction': str(d.get('ReconstructionMethod', '') or d.get('SeriesDescription', '')),
            'corrected_image': ' '.join(codes),
            'scatter_code_alias': 'SCAT' not in codes and any(c in codes for c in SCATTER_ALIASES),
            'decay_correction': str(d.get('DecayCorrection', '')), 'units': str(d.get('Units', '')),
            'injection': injection}


def select_block(frames, injection, tracer):
    """Contiguous ~20-minute block of frames closest to the nominal window start."""
    nominal = NOMINAL_START_MIN[tracer]
    starts = [datetime.fromisoformat(f['start']) for f in frames]
    best = None
    for i in range(len(frames)):
        total = 0.
        for j in range(i, len(frames)):
            if j > i:
                gap = (starts[j] - starts[j - 1]).total_seconds() - frames[j - 1]['duration_seconds']
                if gap < -2 or gap > 10:
                    break
            total += frames[j]['duration_seconds']
            if total > 1206:
                break
            span = (starts[j] - starts[i]).total_seconds() + frames[j]['duration_seconds']
            if abs(total - 1200) <= 6 and abs(span - 1200) <= 10:
                start_min = (starts[i] - injection).total_seconds() / 60
                shift = start_min - nominal
                if best is None or abs(shift) < abs(best[2]):
                    best = (i, j, shift)
    return best


def audit_one(item, mrifree):
    """Ail's DICOM audit with the NACC relaxations, then window selection. Returns a record."""
    pipeline(mrifree)
    strict_check = relaxed_audit()
    from mrifree_pet.inputs import audit_scan
    from mrifree_pet.images import PipelineError
    from mrifree_pet.tracers import nominal_window
    tracer = item['tracer']
    files = sorted(p for p in Path(item['dicom_dir']).rglob('*') if p.is_file())
    if not files:
        raise Skip('empty PET folder')
    info = header_info(files[0])
    try:
        scan = audit_scan({**item, 'frame_policy': 'protocol'})
    except PipelineError as exc:
        raise Skip(f'pipeline DICOM audit: {exc}') from None
    frames = scan['frames']
    injection = info['injection']
    shared_clock = scan.get('frame_grouping') == 'frame_reference' and any('Shared AcquisitionTime' in w for w in scan.get('input_warnings', []))
    if injection is not None:
        first = datetime.fromisoformat(frames[0]['start'])
        if injection > first:
            injection -= timedelta(days=1)
        block = select_block(frames, injection, tracer)
        if block is None:
            raise Skip(f'no contiguous ~20-min block of complete frames ({len(frames)} frames, '
                       f'{sum(f["duration_seconds"] for f in frames):.0f} s)')
        i, j, shift = block
        if abs(shift) > MAX_WINDOW_SHIFT_MIN:
            raise Skip(f'closest 20-min block starts {shift:+.1f} min from the nominal {NOMINAL_START_MIN[tracer]:g} min')
        timing = 'dicom_reported_unvalidated'
        timing_check = ('injection time from RadiopharmaceuticalStartTime; frame starts from '
                        + ('FrameReferenceTime spacing (shared AcquisitionTime)' if shared_clock else 'per-frame AcquisitionTime'))
    else:
        total = sum(f['duration_seconds'] for f in frames)
        if abs(total - 1200) > 6:
            raise Skip(f'no injection time and series is not ~20 min ({len(frames)} frames, {total:.0f} s)')
        i, j, shift = 0, len(frames) - 1, None
        timing = 'protocol_assumed'
        timing_check = 'no RadiopharmaceuticalStartTime; whole ~20-min series used, window protocol_assumed'
    selected = frames[i:j + 1]
    origin = injection or datetime.fromisoformat(selected[0]['start'])
    for f in selected:
        f['relative_start_seconds'] = (datetime.fromisoformat(f['start']) - origin).total_seconds()
    try:
        strict_check(selected)       # the pipeline's original 20-minute rule
    except PipelineError as exc:
        raise Skip(f'selected block fails pipeline acquisition_check: {exc}') from None
    durations = [f['duration_seconds'] for f in selected]
    normalize = info['units'] == 'CNTS' and max(durations) - min(durations) > .1
    return {
        'label': item['image_id'], 'image_id': item['image_id'], 'subject_id': item['subject_id'],
        'session_id': item['session_id'], 'scan_date': item['scan_date'], 'tracer': tracer,
        'source_description': item['metadata']['Description'], 'dicom_dir': item['dicom_dir'],
        'scanner': info['scanner'], 'reconstruction': info['reconstruction'],
        'corrected_image': info['corrected_image'], 'scatter_code_alias': info['scatter_code_alias'],
        'decay_correction': info['decay_correction'], 'source_units': info['units'],
        'requires_count_rate_normalization': normalize,
        'n_frames_total': len(frames), 'selected_frame_indices': list(range(i, j + 1)),
        'frames': [{'relative_start_seconds': f['relative_start_seconds'], 'duration_seconds': f['duration_seconds'],
                    'files': f['files']} for f in selected],
        'window_start_min': selected[0]['relative_start_seconds'] / 60 if injection else None,
        'window_end_min': (selected[-1]['relative_start_seconds'] + selected[-1]['duration_seconds']) / 60 if injection else None,
        'window_shift_min': shift, 'nominal_window_min': list(nominal_window(tracer)),
        'timing_verification': timing, 'timing_check': timing_check,
        'metadata_status': scan.get('metadata_status', 'source_metadata_checked'),
        'metadata_warnings': scan.get('metadata_warnings', ''),
        'input_warnings': scan.get('input_warnings', []),
    }


# ---------------------------------------------------------------- preparation

def prepare_one(record, case, keep_frames, mrifree):
    """Convert the selected frames, motion-correct and average them, write provenance."""
    pipeline(mrifree)
    relaxed_audit()
    from mrifree_pet.images import sha256
    from mrifree_pet.inputs import motion_average
    from mrifree_pet.native_pet import count_frames_to_rate, stack_verified_dicom
    try:
        case.mkdir(parents=True)
        images = [stack_verified_dicom([Path(p) for p in f['files']], case / 'frames' / f'frame_{k}.nii.gz')
                  for k, f in enumerate(record['frames'])]
        durations = [f['duration_seconds'] for f in record['frames']]
        if record['requires_count_rate_normalization']:
            images = count_frames_to_rate(images, durations, case / 'count_rate')
        average, support, transforms = motion_average(images, durations, case / 'motion')
        if not keep_frames:
            for folder in ('frames', 'count_rate'):
                shutil.rmtree(case / folder, ignore_errors=True)
            for p in (case / 'motion').glob('*_frame_*.nii.gz'):
                p.unlink()
        source = sorted(p for f in record['frames'] for p in f['files'])
        provenance = {
            **{k: v for k, v in record.items() if k != 'frames'},
            'frames': [{k: f[k] for k in ('relative_start_seconds', 'duration_seconds')} for f in record['frames']],
            'frame_count': len(record['frames']), 'frame_policy': 'protocol', 'input_format': 'DICOM',
            'resolution_status': 'native_unharmonized', 'resolution_mm': 'unknown',
            'conversion': 'mrifree_pet.native_pet.stack_verified_dicom per frame',
            'source_file_count': len(source), 'source_file_sha256': {p: sha256(Path(p)) for p in source},
            'average_path': str(average), 'native_support_path': str(support),
            'average_sha256': sha256(average), 'native_support_sha256': sha256(support),
            'motion_transforms': transforms, 'intermediate_frames_kept': keep_frames,
            'averaging': 'rigid alignment to first selected frame, then duration-weighted mean (mrifree_pet.inputs.motion_average)',
            'smoothing': 'none; native resolution, not harmonized across scanners',
            'relaxations': {'window_selection': 'contiguous ~20-min block closest to nominal start; pipeline acquisition_check applied to the block',
                            'scatter_code_alias': f"'3SCAT' accepted as scatter correction: {record['scatter_code_alias']}"},
            'prepared_by': str(Path(__file__).resolve()), 'prepared_utc': datetime.now(timezone.utc).isoformat(),
        }
        (case / 'input_provenance.json').write_text(json.dumps(provenance, indent=1) + '\n')
        return provenance
    except Exception:
        shutil.rmtree(case, ignore_errors=True)
        raise


def load_prepared(case):
    from mrifree_pet.images import sha256
    record = json.loads((case / 'input_provenance.json').read_text())
    record['average_path'] = str(case / 'motion/pet_average.nii.gz')
    record['native_support_path'] = str(case / 'motion/native_support.nii.gz')
    if (sha256(Path(record['average_path'])) != record['average_sha256'] or
            sha256(Path(record['native_support_path'])) != record['native_support_sha256']):
        raise Skip(f'{case} changed since preparation; delete it to rebuild')
    return record


def manifest_row(record, case):
    window = record['nominal_window_min']
    has_window = record['window_start_min'] is not None
    return {
        'subject_id': record['subject_id'], 'session_id': record['session_id'], 'image_id': record['image_id'],
        'scan_date': record['scan_date'], 'tracer': record['tracer'],
        'processing_level': 'motion_corrected_average_native_resolution', 'resolution_mm': 'unknown',
        'resolution_status': 'native_unharmonized',
        'window_start_min': f"{record['window_start_min']:.4f}" if has_window else '',
        'window_end_min': f"{record['window_end_min']:.4f}" if has_window else '',
        'nominal_window_start_min': f'{window[0]:g}', 'nominal_window_end_min': f'{window[1]:g}',
        'timing_verification': record['timing_verification'], 'timing_source': 'NACC DICOM; ' + record['timing_check'],
        'frame_count': record['frame_count'], 'frame_policy': 'protocol', 'dropped_frame_count': 0,
        'source_units': record['source_units'],
        'prepared_units': 'CPS' if record['requires_count_rate_normalization'] else record['source_units'],
        'input_format': 'DICOM', 'native_input_status': 'audited_native', 'orientation_status': 'DICOM_header_geometry',
        'intensity_status': 'rescaled_units_and_corrections_checked; decay ' + record['decay_correction'],
        'metadata_status': record['metadata_status'], 'metadata_warnings': record['metadata_warnings'],
        'suvr_interpretation': 'research_suvr_unvalidated', 'metadata_group': '', 'sex': '', 'age': '',
        'source_description': f"NACC {record['source_description']}, {record['scanner']}",
        'pet_path': record['average_path'], 'native_support_path': record['native_support_path'],
        'input_preparation_provenance': str(case / 'input_provenance.json'),
    }


def audit_fields(record):
    fmt = lambda v: '' if v is None else f'{v:.2f}'
    return dict(scanner=record['scanner'], reconstruction=record['reconstruction'], n_frames_total=record['n_frames_total'],
                selected_frames=len(record['frames']), window_start_min=fmt(record['window_start_min']),
                window_end_min=fmt(record['window_end_min']), window_shift_min=fmt(record['window_shift_min']),
                timing_verification=record['timing_verification'], corrected_image=record['corrected_image'],
                scatter_code_alias=record['scatter_code_alias'])


def write_metadata(pairs, out):
    """The pair list (one row per pair) as one row per PET in the pipeline's pair-list schema."""
    rows = {}
    with pairs.open(newline='') as f:
        for r in csv.DictReader(f):
            row = {'pet_scan_id': r['pet_image_id'].strip(), 'subject_id': r['NACCID'].strip(),
                   'pet_visit': 'd' + r['pet_date'].replace('-', ''), 'pet_description': r['pet_descriptors'],
                   'pet_acquisition_date': r['pet_date'], 'pet_type': 'ORIGINAL', 'pet_tracers': r['pet_tracers']}
            if rows.setdefault(row['pet_scan_id'], row) != row:
                raise SystemExit(f"conflicting PET rows in {pairs}: {row['pet_scan_id']}")
    path = out / 'nacc_pet_metadata.csv'
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        w.writeheader()
        w.writerows(rows.values())
    return path, rows


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pet-dir', type=Path, default=NACC_ROOT / 'nacc_dl/NACC_PET')
    p.add_argument('--pairs', type=Path, default=PAIRS, help='PET-MRI pair list (one row per pair)')
    p.add_argument('--out', type=Path, required=True, help='prepared inputs, manifests and audit go here')
    p.add_argument('--sessions', nargs='+', help='only these PET image ids, e.g. I<image_id>')
    p.add_argument('--tracer', choices=sorted(CONFIGS), help='only this tracer')
    p.add_argument('--mrifree', type=Path, default=MRIFREE_ROOT)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--check-only', action='store_true', help='audit and window selection only; no images written')
    p.add_argument('--keep-frames', action='store_true')
    args = p.parse_args(argv)
    for name in ('pet_dir', 'pairs', 'out', 'mrifree'):
        setattr(args, name, getattr(args, name).resolve())
    pipeline(args.mrifree)
    from mrifree_pet.inputs import discover
    from mrifree_pet.pipeline import check

    args.out.mkdir(parents=True, exist_ok=True)
    metadata, pets = write_metadata(args.pairs, args.out)
    _, items = discover(scans_dir=args.pet_dir, metadata_csv=metadata)
    for item in items:
        declared = pets[item['image_id']]['pet_tracers']
        if item['tracer'] != declared:
            raise SystemExit(f"{item['image_id']}: tracer from description {item['tracer']} != pair list {declared}")
    if args.sessions:
        unknown = set(args.sessions) - {i['image_id'] for i in items}
        if unknown:
            p.error('unknown image ids: ' + ', '.join(sorted(unknown)))
        items = [i for i in items if i['image_id'] in set(args.sessions)]
    if args.tracer:
        items = [i for i in items if i['tracer'] == args.tracer]

    audit, records, todo = {}, {}, []
    for item in items:
        label = item['image_id']
        audit[label] = {'label': label, 'tracer': item['tracer']}
        case = args.out / label
        if not args.check_only and (case / 'input_provenance.json').is_file():
            try:
                records[label] = load_prepared(case)
                audit[label].update(status='reused', **audit_fields(records[label]))
            except Skip as exc:
                audit[label].update(status='skipped', reason=str(exc))
        elif not args.check_only and case.exists():
            audit[label].update(status='skipped', reason=f'{case} exists without input_provenance.json; delete it to rebuild')
        else:
            todo.append(item)

    # 1. Header audit and window selection, in parallel.
    eligible = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(audit_one, item, args.mrifree): item['image_id'] for item in todo}
        for future in as_completed(futures):
            label = futures[future]
            try:
                record = future.result()
                audit[label].update(status='eligible', **audit_fields(record))
                eligible.append(record)
            except Skip as exc:
                audit[label].update(status='skipped', reason=str(exc))
            except Exception as exc:
                audit[label].update(status='skipped', reason=f'audit error: {type(exc).__name__}: {exc}')
    print(f'audited {len(items)} PET: {len(eligible)} to prepare, {len(records)} reused, '
          f'{sum(r["status"] == "skipped" for r in audit.values())} skipped', flush=True)

    # 2. Conversion, motion correction and averaging, in parallel.
    crashed = []
    if eligible and not args.check_only:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(prepare_one, r, args.out / r['label'], args.keep_frames, args.mrifree): r['label']
                       for r in sorted(eligible, key=lambda r: r['label'])}
            for n, future in enumerate(as_completed(futures), 1):
                label = futures[future]
                try:
                    records[label] = future.result()
                    audit[label]['status'] = 'prepared'
                except BrokenProcessPool:
                    crashed.append(label)
                    shutil.rmtree(args.out / label, ignore_errors=True)
                    audit[label].update(status='skipped', reason='worker process killed; rerun to retry')
                except Exception as exc:
                    audit[label].update(status='skipped', reason=f'preparation failed: {type(exc).__name__}: {exc}')
                print(f"[{n}/{len(eligible)}] {label}: {audit[label]['status']}"
                      f"{' - ' + audit[label]['reason'] if audit[label].get('reason') else ''}", flush=True)

    # 3. Audit table, one manifest per tracer, pipeline validation.
    with (args.out / ('audit_check_only.csv' if args.check_only else 'audit.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit[k] for k in sorted(audit))
    summary = {'pet': len(audit)}
    for status in ('eligible', 'prepared', 'reused', 'skipped'):
        summary[status] = sum(r['status'] == status for r in audit.values())
    if not args.check_only:
        by_tracer = {}
        for label in sorted(records):
            by_tracer.setdefault(records[label]['tracer'], []).append(manifest_row(records[label], args.out / label))
        for tracer, rows in by_tracer.items():
            manifest = args.out / f'manifest_{tracer}.csv'
            with manifest.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            result = check(args.mrifree / 'configs' / CONFIGS[tracer], manifest)
            summary[f'manifest_{tracer}'] = {'path': str(manifest), 'scans_passing_pipeline_check': result['scans_checked']}
    print(json.dumps(summary, indent=2))
    if crashed:
        sys.exit(f'{len(crashed)} PET not prepared because a worker process was killed; rerun with fewer --workers')


if __name__ == '__main__':
    main()
