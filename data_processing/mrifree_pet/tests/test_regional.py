import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from mrifree_pet.images import PipelineError, volume
from mrifree_pet.pipeline import check, read_config, run
from mrifree_pet.regional import prepare_regions, quantify_run, sample_regions
from tests.phantom import create_demo


def simple_regions(tmp_path):
    shape = (12, 10, 8)
    affine = np.diag([2., 2., 2., 1.])
    labels = np.zeros(shape); labels[:2] = 1; labels[2:5] = 2
    pet = np.ones(shape); pet[labels == 1] = 2; pet[labels == 2] = 4
    fixed = volume(pet, affine)
    target = labels > 0
    reference = np.zeros(shape, dtype=bool); reference[8:10] = True
    nib.save(volume(labels, affine), tmp_path / 'atlas.nii.gz')
    definitions = {'schema_version': 1, 'regions': [
        {'name': 'LEFT', 'labels': [1]}, {'name': 'RIGHT', 'labels': [2]},
        {'name': 'BOTH', 'labels': [1, 2]}, {'name': 'WHOLECEREBELLUM', 'mask': 'reference'},
        {'name': 'ABSENT', 'labels': [99]},
        {'name': 'NOT_AVAILABLE', 'unavailable_reason': 'validated_mask_required'}]}
    (tmp_path / 'regions.json').write_text(json.dumps(definitions))
    cfg = {'min_coverage': .995, 'regional': {'atlas_id': 'synthetic',
        'atlas': str(tmp_path / 'atlas.nii.gz'), 'definitions': str(tmp_path / 'regions.json'),
        'space_compatibility': 'test-only exact phantom space'}}
    return cfg, fixed, target, reference, pet


def test_known_uptake_and_volume_weighted_bilateral(tmp_path):
    cfg, fixed, target, reference, pet = simple_regions(tmp_path)
    prepared = prepare_regions(cfg, fixed, target, reference)
    wide, details = sample_regions(pet, np.ones(pet.shape), 1., prepared)
    assert wide['LEFT_SUVR'] == 2
    assert wide['RIGHT_SUVR'] == 4
    # Unequal region sizes: union mean is 3.2, NOT unweighted mean 3.0.
    assert wide['BOTH_SUVR'] == pytest.approx(3.2)
    both = next(r for r in details if r['roi'] == 'BOTH')
    assert both['suvr_median'] == 4
    assert both['suvr_std'] == pytest.approx(np.std(pet[target]))
    assert wide['BOTH_ATLAS_VOLUME_MM3'] == pytest.approx(400 * 8)
    assert wide['WHOLECEREBELLUM_SUVR'] == 1
    assert wide['ABSENT_SUVR'] == '' and wide['ABSENT_ATLAS_VOLUME_MM3'] == ''
    assert next(r for r in details if r['roi'] == 'ABSENT')['status'] == 'missing_atlas_labels:99'
    assert wide['NOT_AVAILABLE_SUVR'] == ''


def test_partial_fov_not_silently_ignored_and_nonpositive_values_retained(tmp_path):
    cfg, fixed, target, reference, pet = simple_regions(tmp_path)
    prepared = prepare_regions(cfg, fixed, target, reference)
    support = np.ones(pet.shape); support[0] = 0
    wide, details = sample_regions(pet, support, 1., prepared)
    assert wide['LEFT_SUVR'] == ''
    assert next(r for r in details if r['roi'] == 'LEFT')['status'] == 'insufficient_coverage'
    assert wide['RIGHT_SUVR'] == 4
    pet[0] = -2
    wide, _ = sample_regions(pet, np.ones(pet.shape), 1., prepared)
    assert wide['LEFT_SUVR'] == pytest.approx(0)


def test_noninteger_atlas_and_duplicate_names_rejected(tmp_path):
    cfg, fixed, target, reference, pet = simple_regions(tmp_path)
    atlas = nib.load(cfg['regional']['atlas'])
    nib.save(volume(atlas.get_fdata() * .5, atlas.affine), cfg['regional']['atlas'])
    with pytest.raises(PipelineError, match='integer'):
        prepare_regions(cfg, fixed, target, reference)
    cfg, fixed, target, reference, pet = simple_regions(tmp_path)
    defs = json.loads(Path(cfg['regional']['definitions']).read_text())
    defs['regions'].append(defs['regions'][0])
    Path(cfg['regional']['definitions']).write_text(json.dumps(defs))
    with pytest.raises(PipelineError, match='duplicate'):
        prepare_regions(cfg, fixed, target, reference)


def test_atlas_is_resampled_using_world_coordinates(tmp_path):
    cfg, fixed, target, reference, pet = simple_regions(tmp_path)
    im = nib.load(cfg['regional']['atlas'])
    shifted = im.affine.copy(); shifted[0, 3] += 2
    nib.save(volume(im.get_fdata(), shifted), cfg['regional']['atlas'])
    prepared = prepare_regions(cfg, fixed, target, reference)
    wide, _ = sample_regions(pet, np.ones(pet.shape), 1., prepared)
    assert wide['LEFT_SUVR'] == pytest.approx(3.)
    shifted[0, 3] += 1000
    nib.save(volume(im.get_fdata(), shifted), cfg['regional']['atlas'])
    with pytest.raises(PipelineError, match='volume'):
        prepare_regions(cfg, fixed, target, reference)


def add_phantom_atlas(cfg_path):
    root = cfg_path.parent
    target = nib.load(root / 'target.nii.gz')
    data = target.get_fdata() > .5
    x = np.indices(data.shape)[0]
    labels = np.where(data, np.where(x < 24, 1, 2), 0)
    nib.save(volume(labels, target.affine), root / 'atlas.nii.gz')
    (root / 'regions.json').write_text(json.dumps({'schema_version': 1, 'regions': [
        {'name': 'CTX_LH_TEST', 'labels': [1]}, {'name': 'CTX_RH_TEST', 'labels': [2]},
        {'name': 'SUMMARY', 'labels': [1, 2]}, {'name': 'WHOLECEREBELLUM', 'mask': 'reference'},
        {'name': 'COMPOSITE_REF', 'unavailable_reason': 'validated_mask_required'}]}))
    cfg = json.loads(cfg_path.read_text())
    cfg['regional'] = {'atlas_id': 'phantom', 'atlas': 'atlas.nii.gz', 'definitions': 'regions.json',
                       'space_compatibility': 'test-only exact phantom space'}
    (root / 'regional_config.json').write_text(json.dumps(cfg))
    return root / 'regional_config.json'


def external_phantom(tmp_path):
    cfg, manifest = create_demo(tmp_path / 'input')
    with manifest.open(newline='') as f:
        reader = csv.DictReader(f); fields, rows = reader.fieldnames, list(reader)
    rows[0]['pet_path'] = 'template.nii.gz'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return cfg, manifest


def test_regional_from_run_reuses_images_and_keeps_original_results(tmp_path):
    cfg, manifest = external_phantom(tmp_path)
    source = tmp_path / 'original'
    run(cfg, manifest, source, already_normalized=True)
    original = (source / 'measurements.csv').read_bytes()
    regional_cfg = add_phantom_atlas(cfg)
    report = quantify_run(regional_cfg, source, tmp_path / 'regional')
    assert report['processed'] == 1 and report['failed'] == 0
    row = next(csv.DictReader((tmp_path / 'regional/regional_measurements.csv').open()))
    global_row = next(csv.DictReader((source / 'measurements.csv').open()))
    assert float(row['SUMMARY_SUVR']) == pytest.approx(float(global_row['suvr']), rel=1e-5)
    assert row['WHOLECEREBELLUM_SUVR'] == '1.0'
    assert row['COMPOSITE_REF_SUVR'] == ''
    assert row['centiloid'] == ''
    assert 'SUMMARY_VOLUME' not in row
    assert (source / 'measurements.csv').read_bytes() == original
    assert (tmp_path / 'regional/regional_atlas_used.nii.gz').is_file()
    assert (tmp_path / 'regional/regional_qc_DEMO.png').is_file()
    with pytest.raises(PipelineError, match='new or empty'):
        quantify_run(regional_cfg, source, tmp_path / 'regional')
    # Changed registered image must not silently reuse stale global results.
    image_path = next(source.glob('*/pet_mni.nii.gz'))
    im = nib.load(image_path); data = im.get_fdata(); data[24:] *= 2
    nib.save(volume(data, im.affine), image_path)
    report = quantify_run(regional_cfg, source, tmp_path / 'changed')
    assert report['failed'] == 1
    assert 'SUVR disagrees' in report['failures'][0]['error']


def test_new_batch_with_regional_config_exports_both_sets(tmp_path):
    cfg, manifest = external_phantom(tmp_path)
    regional_cfg = add_phantom_atlas(cfg)
    preflight = check(regional_cfg, manifest, already_normalized=True)
    assert preflight['regional']['available_regions'] == 4
    result = run(regional_cfg, manifest, tmp_path / 'batch', already_normalized=True)
    assert result['regional_quantification']['processed'] == 1
    assert (tmp_path / 'batch/measurements.csv').is_file()
    assert (tmp_path / 'batch/regional_long.csv').is_file()
