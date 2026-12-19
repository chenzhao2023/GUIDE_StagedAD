import csv
import json

import nibabel as nib
import numpy as np
import pytest

from tests.phantom import create_demo
from mrifree_pet.images import PipelineError, volume
from mrifree_pet.pipeline import check, read_config, read_manifest, run


def edit_manifest(path, **updates):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    rows[0].update(updates)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize('update,match', [
    ({'tracer': 'FBB'}, '90–110'),
    ({'processing_level': 'raw'}, 'Step 4'),
    ({'window_end_min': '60'}, '50–70'),
    ({'subject_id': '../outside'}, 'unsafe'),
])
def test_bad_metadata_rejected(tmp_path, update, match):
    _, manifest = create_demo(tmp_path / 'input')
    edit_manifest(manifest, **update)
    with pytest.raises(PipelineError, match=match):
        read_manifest(manifest)


def test_mixed_processing_resolutions_rejected(tmp_path):
    _, manifest = create_demo(tmp_path / 'input')
    with manifest.open(newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    rows.append(dict(rows[0], image_id='OTHER', pet_path='other.nii', resolution_mm='8'))
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(PipelineError, match='Mixed 6/8'):
        read_manifest(manifest)


def test_unvalidated_calibration_rejected(tmp_path):
    cfg, _ = create_demo(tmp_path / 'input')
    settings = json.loads(cfg.read_text())
    settings['calibration'] = {'slope': 100, 'intercept': -100}
    cfg.write_text(json.dumps(settings))
    with pytest.raises(PipelineError, match='calibration must be null'):
        read_config(cfg)


def test_wrong_grid_cannot_skip_registration(tmp_path):
    cfg, manifest = create_demo(tmp_path / 'input')
    with pytest.raises(PipelineError, match='exactly on'):
        check(cfg, manifest, already_normalized=True)


def test_missing_timing_requires_explicit_opt_in_and_remains_blank(tmp_path):
    cfg, manifest = create_demo(tmp_path / 'input')
    with manifest.open(newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    extras = ['timing_verification','nominal_window_start_min','nominal_window_end_min','timing_source']
    fields += extras
    rows[0].update(window_start_min='', window_end_min='', timing_verification='protocol_assumed',
                   nominal_window_start_min='50', nominal_window_end_min='70', timing_source='Test protocol; actual unknown')
    with manifest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    with pytest.raises(PipelineError, match='Actual acquisition timing is missing'):
        read_manifest(manifest)
    parsed=read_manifest(manifest, allow_unverified_timing=True)
    assert parsed[0]['window_start_min']==''
    assert parsed[0]['window_end_min']==''
    assert parsed[0]['timing_verification']=='protocol_assumed'


def test_external_normalization_exports_results_and_provenance(tmp_path):
    cfg, manifest = create_demo(tmp_path / 'input')
    # Use the unshifted phantom as an externally registered PET.
    edit_manifest(manifest, pet_path='template.nii.gz')
    out = tmp_path / 'results'
    report = run(cfg, manifest, out, already_normalized=True)
    assert report['processed'] == 1 and report['failed'] == 0
    row = next(csv.DictReader((out / 'measurements.csv').open()))
    truth = json.loads((cfg.parent / 'ground_truth.json').read_text())
    assert float(row['suvr']) == pytest.approx(truth['unwarped_suvr'], rel=1e-6)
    assert row['centiloid'] == ''
    assert row['centiloid_status'] == 'not_calibrated'
    assert row['status'] == 'needs_visual_review'
    assert 'native_FOV_not_checked' in row['warnings']
    assert (out / 'visual_review.csv').is_file()
    provenance = json.loads(next(out.glob('*/provenance.json')).read_text())
    assert provenance['input_image']['sha256']
    assert provenance['visual_review'] == 'pending'
    assert next(out.glob('*/qc.png')).stat().st_size > 1000
    with pytest.raises(PipelineError, match='new or empty'):
        run(cfg, manifest, out, already_normalized=True)


@pytest.mark.registration
def test_real_registration_on_known_translation(tmp_path):
    pytest.importorskip('ants')
    cfg, manifest = create_demo(tmp_path / 'input')
    out = tmp_path / 'results'
    report = run(cfg, manifest, out)
    if report['failed']:
        pytest.fail(next(out.glob('*/error.txt')).read_text())
    row = next(csv.DictReader((out / 'measurements.csv').open()))
    truth = json.loads((cfg.parent / 'ground_truth.json').read_text())
    assert float(row['suvr']) == pytest.approx(truth['unwarped_suvr'], rel=.03)
    assert float(row['reference_coverage']) == 1.
    assert next(out.glob('*/ants_0GenericAffine.mat')).is_file()
    assert next(out.glob('*/ants_1Warp.nii.gz')).is_file()
    warped = nib.load(next(out.glob('*/pet_mni.nii.gz')))
    fixed = nib.load(cfg.parent / 'template.nii.gz')
    assert np.allclose(warped.affine, fixed.affine)

