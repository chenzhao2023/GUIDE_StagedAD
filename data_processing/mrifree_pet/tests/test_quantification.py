from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from mrifree_pet.images import PipelineError, binary_mask, load_volume, measure, volume


@pytest.fixture
def arrays():
    pet = np.ones((12, 12, 12), dtype=np.float32)
    target = np.zeros(pet.shape, dtype=bool)
    reference = target.copy()
    target[2:5, 2:5, 6:9] = True
    reference[7:10, 7:10, 2:5] = True
    pet[target] = 1.8
    return pet, np.ones_like(pet), target, reference


def test_known_suvr_and_global_scaling_invariance(arrays):
    pet, cov, target, ref = arrays
    a = measure(pet, cov, target, ref, .995)
    b = measure(pet * 147, cov, target, ref, .995)
    assert a['suvr'] == pytest.approx(1.8)
    assert b['suvr'] == pytest.approx(a['suvr'])


def test_incomplete_cerebellum_rejected(arrays):
    pet, cov, target, ref = arrays
    cov[7:9, 7:9, 2:4] = 0
    with pytest.raises(PipelineError, match='reference coverage'):
        measure(pet, cov, target, ref, .995)


def test_zero_reference_rejected(arrays):
    pet, cov, target, ref = arrays
    pet[ref] = 0
    with pytest.raises(PipelineError, match='means must be positive'):
        measure(pet, cov, target, ref, .995)


def test_nonpositive_voxels_are_not_silently_excluded(arrays):
    pet, cov, target, ref = arrays
    pet[2, 2, 6] = -1
    result = measure(pet, cov, target, ref, .995)
    assert result['target_mean'] == pytest.approx(pet[target].mean())
    assert 'target_nonpositive_voxels' in result['warnings']


def test_nonfinite_rejected(tmp_path):
    data = np.ones((8, 8, 8))
    data[3, 3, 3] = np.nan
    p = tmp_path / 'nan.nii.gz'
    nib.save(volume(data, np.eye(4)), p)
    with pytest.raises(PipelineError, match='non-finite'):
        load_volume(p)


def test_dynamic_scan_is_not_silently_averaged(tmp_path):
    p = tmp_path / 'dynamic.nii.gz'
    nib.save(volume(np.ones((8, 8, 8, 4)), np.eye(4)), p)
    with pytest.raises(PipelineError, match='averaged 3D'):
        load_volume(p)


def test_singleton_frame_accepted(tmp_path):
    p = tmp_path / 'single.nii.gz'
    nib.save(volume(np.ones((8, 8, 8, 1)), np.eye(4)), p)
    im, _ = load_volume(p)
    assert im.shape == (8, 8, 8)


def test_conflicting_forms_require_explicit_policy(tmp_path):
    im = volume(np.ones((8, 8, 8)), np.eye(4))
    q = np.eye(4)
    q[1, 1] = -1
    im.set_qform(q, code=1)
    p = tmp_path / 'conflict.nii'
    nib.save(im, p)
    with pytest.raises(PipelineError, match='qform/sform conflict'):
        load_volume(p)
    corrected, metadata = load_volume(p, 'sform')
    assert metadata['qform_sform_conflict']
    assert np.allclose(corrected.affine, np.eye(4))
    assert np.allclose(corrected.get_qform(), corrected.get_sform())


def test_mask_mapping_uses_world_coordinates(tmp_path):
    affine = np.eye(4)
    affine[0, 3] = 2
    data = np.zeros((10, 10, 10))
    data[2:4, 2:4, 2:4] = 1
    p = tmp_path / 'translated.nii.gz'
    nib.save(volume(data, affine), p)
    fixed = volume(np.ones(data.shape), np.eye(4))
    mask, _ = binary_mask(p, fixed, 'strict', .01)
    assert mask[4:6, 2:4, 2:4].all()
    assert not mask[2:4, 2:4, 2:4].any()
    assert mask.sum() == 8


def test_truncated_mask_rejected(tmp_path):
    p = tmp_path / 'mask.nii.gz'
    nib.save(volume(np.ones((10, 10, 10)), np.eye(4)), p)
    with pytest.raises(PipelineError, match='mask volume changes'):
        binary_mask(p, volume(np.ones((5, 5, 5)), np.eye(4)), 'strict', .01)


def test_probability_mask_rejected(tmp_path):
    p = tmp_path / 'mask.nii.gz'
    nib.save(volume(np.full((10, 10, 10), .5), np.eye(4)), p)
    with pytest.raises(PipelineError, match='binary'):
        binary_mask(p, volume(np.ones((10, 10, 10)), np.eye(4)), 'strict', .01)

