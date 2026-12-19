"""Run the MRI-free PET pipeline (registration, global + regional SUVR) on prepared PET.

Shared by OASIS-3 and NACC. Input is the folder written by build_mrifree_inputs_oasis.py
(oasis_data/scripts) or build_mrifree_inputs_nacc.py (nacc_data/scripts), with one
manifest_<TRACER>.csv per tracer. Each session is run by mrifree_pet.pipeline.run in its own directory, so a
rerun skips finished sessions and one failure never affects another:

  <out>/<TRACER>/sessions/<label>/       pipeline output for one session
  <out>/<TRACER>/regional_measurements.csv   all successful sessions, one row each
  <out>/<TRACER>/failed_sessions.csv         sessions whose run failed, with the error

The template is chosen per tracer: FBP (AV45) -> rPOP FBP template,
PIB -> Turku/MAGIA PiB template (configs/*_raw_native_regional.json).

--registration affine (variant, not the pipeline's method): the pipeline's affine + SyN
PET-to-template registration is replaced by its affine stage only. Everything else is the
pipeline's own pipeline.run (masks, global and regional SUVR, coverage check, QC, provenance).
The pipeline files are not changed: a copy of each config with registration.transform
"Affine" and a method_id ending in "_affine_only" is written to <out>/configs/, and
mrifree_pet.registration.register is replaced at run time by register_affine below, which
is the pipeline's register() with type_of_transform "Affine" and no Jacobian check (an affine
transform cannot fold).
Run with the MRI-free environment: /app/data/MRI-Free_PET/.venv_local/bin/python
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

MRIFREE_ROOT = Path('/app/data/MRI-Free_PET')
CONFIGS = {'FBP': 'av45_raw_native_regional.json', 'FBB': 'fbb_raw_native_regional.json',
           'PIB': 'pib_raw_native_regional.json'}
OK = ('needs_visual_review', 'measured')
DUPLICATES = ('pet_input.nii.gz', 'template_input.nii.gz')   # registration copies of the inputs


def read_rows(path):
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def affine_config(source, out_dir):
    """Copy a pipeline config for the affine-only variant, with absolute asset paths."""
    cfg = json.loads(source.read_text())
    for key in ('template', 'target_mask', 'reference_mask', 'template_source_record'):
        if cfg.get(key):
            cfg[key] = str((source.parent / cfg[key]).resolve())
    for key in ('atlas', 'definitions', 'source_record'):
        if cfg.get('regional', {}).get(key):
            cfg['regional'][key] = str((source.parent / cfg['regional'][key]).resolve())
    cfg['method_id'] += '_affine_only'
    cfg['registration']['transform'] = 'Affine'
    cfg['interpretation'] = ('VARIANT: affine-only PET-to-template registration (SyN stage removed) applied by '
                             'oasis_data/scripts/run_mrifree_batch.py. ' + cfg.get('interpretation', ''))
    cfg['variant_of'] = str(source.resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / source.name.replace('.json', '_affine_only.json')
    target.write_text(json.dumps(cfg, indent=2) + '\n')
    return target


def register_affine(pet, fixed, out, settings, native_support=None):
    """mrifree_pet.registration.register with the SyN stage removed (affine only)."""
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    import random

    import ants
    import nibabel as nib
    import numpy as np
    from ants.config import set_ants_deterministic
    from mrifree_pet.images import PipelineError, volume

    if settings.get("transform") != "Affine":
        raise PipelineError("register_affine requires an affine-only config")
    seed = settings.get("seed", 2026)
    set_ants_deterministic(False, seed_value=seed)
    np.random.seed(seed)
    random.seed(seed)
    moving_path, fixed_path = out / "pet_input.nii.gz", out / "template_input.nii.gz"
    nib.save(pet, moving_path)
    nib.save(fixed, fixed_path)
    moving, target = ants.image_read(str(moving_path)), ants.image_read(str(fixed_path))

    def registration_copy(im):
        arr = im.numpy()
        positive = arr[arr > 0]
        if positive.size < 100:
            raise PipelineError("Too little positive PET/template signal for registration")
        scale = float(np.percentile(positive, 99.5))
        return im.new_image_like(np.clip(arr / scale, 0, 1).astype(np.float32))

    result = ants.registration(
        fixed=registration_copy(target), moving=registration_copy(moving),
        type_of_transform="Affine", outprefix=str(out / "ants_"), aff_metric="mattes",
        aff_iterations=tuple(settings.get("aff_iterations", [1000, 500, 250, 100])),
        aff_shrink_factors=(6, 4, 2, 1), aff_smoothing_sigmas=(3, 2, 1, 0),
        singleprecision=True, verbose=False,
    )
    transforms = result["fwdtransforms"]
    warped = ants.apply_transforms(fixed=target, moving=moving, transformlist=transforms,
                                   interpolator="linear", defaultvalue=0)
    support = ants.apply_transforms(
        fixed=target, moving=moving.new_image_like(np.ones(moving.shape, dtype=np.float32) if native_support is None else native_support.get_fdata().astype(np.float32)),
        transformlist=transforms, interpolator="linear", defaultvalue=0,
    )
    warped_path, coverage_path = out / "pet_mni.nii.gz", out / "coverage_mni.nii.gz"
    ants.image_write(warped, str(warped_path))
    ants.image_write(support, str(coverage_path))
    w, cov = nib.load(warped_path), nib.load(coverage_path)
    if w.shape != fixed.shape or not np.allclose(w.affine, fixed.affine, atol=1e-4):
        raise PipelineError("Registration output grid disagrees with template")
    nib.save(volume(w.get_fdata(), fixed.affine), warped_path)
    nib.save(volume(cov.get_fdata(), fixed.affine), coverage_path)
    return w.get_fdata(), cov.get_fdata(), {
        "backend": "antspy", "settings": settings, "variant": "affine_only_no_SyN",
        "native_support": "motion-correction intersection" if native_support is not None else "full native FOV",
        "fwdtransforms": [str(Path(p).resolve()) for p in transforms],
        "invtransforms": [str(Path(p).resolve()) for p in result["invtransforms"]],
        "jacobian": None, "threads": 1,
        "registration_intensity_copy": "clip at zero and positive-voxel 99.5th percentile; divide by that percentile",
        "affine_metric": "mattes", "deformable_metric": None, "seed": seed,
        "quantification_interpolation": "linear; original unscaled uptake; no Jacobian modulation",
    }


def finished(session_dir):
    """True if the session has one complete, successful global + regional row."""
    result = session_dir / 'regional_measurements.csv'
    if not result.is_file():
        return False
    _, rows = read_rows(result)
    return (len(rows) == 1 and rows[0].get('global_status') in OK and
            rows[0].get('regional_status') in OK and bool(rows[0].get('global_suvr')))


def run_session(config, fields, row, session_dir, manifest_dir, registration='syn'):
    """One single-row manifest -> one pipeline run. Returns None or an error message."""
    from mrifree_pet.pipeline import run
    if registration == 'affine':
        import mrifree_pet.registration
        mrifree_pet.registration.register = register_affine
    if session_dir.exists():
        shutil.rmtree(session_dir)        # leftover of a failed/interrupted attempt; ours to replace
    manifest = manifest_dir / f"{row['image_id']}.csv"
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    try:
        run(config, manifest, session_dir, compact=True)
    except Exception:
        return traceback.format_exc(limit=3).strip().splitlines()[-1]
    if not finished(session_dir):
        error = list(session_dir.rglob('error.txt'))
        return error[0].read_text().strip().splitlines()[-1] if error else 'run finished without a successful row'
    case = next(p for p in session_dir.iterdir() if p.is_dir() and p.name != '.internal')
    for name in DUPLICATES:
        (case / name).unlink(missing_ok=True)
    return None


def merge(tracer_dir, labels, failures):
    rows, fields = [], []
    for label in labels:
        path = tracer_dir / 'sessions' / label / 'regional_measurements.csv'
        if finished(path.parent):
            names, found = read_rows(path)
            fields += [n for n in names if n not in fields]
            rows += found
    if rows:
        with (tracer_dir / 'regional_measurements.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    with (tracer_dir / 'failed_sessions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'error'])
        writer.writeheader()
        writer.writerows({'image_id': k, 'error': v} for k, v in sorted(failures.items()))
    return len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prepared', type=Path, required=True, help="output folder of build_mrifree_inputs_oasis.py or build_mrifree_inputs_nacc.py")
    p.add_argument('--out', type=Path, required=True, help='results root; one subfolder per tracer')
    p.add_argument('--tracer', choices=sorted(CONFIGS), help='only this tracer (default: every manifest found)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--mrifree', type=Path, default=MRIFREE_ROOT)
    p.add_argument('--registration', choices=['syn', 'affine'], default='syn',
                   help="syn: the pipeline's own affine + SyN (default); affine: affine-only variant")
    args = p.parse_args(argv)
    for name in ('prepared', 'out', 'mrifree'):
        setattr(args, name, getattr(args, name).resolve())
    sys.path.insert(0, str(args.mrifree.resolve()))
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mrifree-mpl')
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = '1'

    summary = {}
    for tracer in ([args.tracer] if args.tracer else sorted(CONFIGS)):
        manifest = args.prepared / f'manifest_{tracer}.csv'
        if not manifest.is_file():
            continue
        config = args.mrifree / 'configs' / CONFIGS[tracer]
        if args.registration == 'affine':
            config = affine_config(config, args.out / 'configs')
        tracer_dir = args.out / tracer
        manifest_dir = tracer_dir / '.manifests'
        manifest_dir.mkdir(parents=True, exist_ok=True)
        (tracer_dir / 'sessions').mkdir(exist_ok=True)
        fields, rows = read_rows(manifest)
        todo = [r for r in rows if not finished(tracer_dir / 'sessions' / r['image_id'])]
        print(f'{tracer}: {len(rows)} sessions, {len(rows) - len(todo)} already done, {len(todo)} to run', flush=True)
        failures = {}
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(run_session, config, fields, r, tracer_dir / 'sessions' / r['image_id'], manifest_dir,
                                   args.registration):
                       r['image_id'] for r in todo}
            for n, future in enumerate(as_completed(futures), 1):
                label = futures[future]
                try:
                    error = future.result()
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                if error:
                    failures[label] = error
                print(f'[{tracer} {n}/{len(todo)}] {label}: {"FAILED - " + error if error else "done"}', flush=True)
        merged = merge(tracer_dir, [r['image_id'] for r in rows], failures)
        summary[tracer] = {'sessions': len(rows), 'successful': merged, 'failed': len(failures),
                           'results_csv': str(tracer_dir / 'regional_measurements.csv'),
                           'failed_csv': str(tracer_dir / 'failed_sessions.csv')}
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
