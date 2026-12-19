import csv,json
from pathlib import Path
from unittest.mock import patch
import nibabel as nib
import numpy as np
import pydicom
import pytest
from tests.test_inputs import raw_fixture
from mrifree_pet.inputs import audit_scan,discover,prepare_inputs
from mrifree_pet.images import PipelineError,volume
from mrifree_pet.pipeline import read_manifest


def fixture(tmp_path):
 folder,_=raw_fixture(tmp_path/'data')
 meta,items=discover(tmp_path/'data');item=items[0];item['frame_policy']='four-frame-no-timing'
 return folder,meta,item


def change(folder,fn):
 for p in folder.glob('*.dcm'):
  d=pydicom.dcmread(p);fn(p,d);d.save_as(p,enforce_file_format=True)


def test_four_complete_early_frames_ignore_duration_window_and_gaps(tmp_path):
 folder,_,item=fixture(tmp_path)
 item['metadata']['Description']='AV45_EARLY'
 change(folder,lambda p,d:setattr(d,'ActualFrameDuration',15000))
 scan=audit_scan(item)
 assert scan['frame_count']==4 and scan['timing_verification']=='not_evaluated_four_frame'
 assert scan['dicom_reported_window_start_min'] is None
 item['frame_policy']='protocol'
 with pytest.raises(PipelineError,match='Early-phase'):audit_scan(item)


def test_three_frames_stay_rejected_and_geometry_is_not_disabled(tmp_path):
 folder,_,item=fixture(tmp_path)
 for p in folder.glob('frame3*'):p.unlink()
 with pytest.raises(PipelineError,match='exactly 4'):audit_scan(item)


def test_missing_duration_and_acquisition_clock_do_not_block_four_volumes(tmp_path):
 folder,_,item=fixture(tmp_path)
 def remove(p,d):
  del d.ActualFrameDuration;del d.AcquisitionTime
 change(folder,remove)
 scan=audit_scan(item)
 assert scan['frame_count']==4
 assert all(f['duration_seconds'] is None for f in scan['frames'])


def test_missing_slice_still_rejected(tmp_path):
 folder,_,item=fixture(tmp_path);next(folder.glob('frame2*')).unlink()
 with pytest.raises(PipelineError,match='slice'):audit_scan(item)


def test_prepared_four_frame_manifest_has_blank_windows_and_explicit_policy(tmp_path):
 folder,meta,item=fixture(tmp_path);item['metadata']['Description']='AV45_EARLY'
 scan=audit_scan(item)
 def convert(source,output,executable):
  output.mkdir(parents=True)
  p=output/'frame.nii.gz';nib.save(volume(np.ones((8,8,8)),np.eye(4)),p)
  return {'images':[str(p)]}
 def average(images,durations,output):
  output.mkdir(parents=True);a=output/'average.nii.gz';cov=output/'support.nii.gz'
  nib.save(volume(np.ones((8,8,8)),np.eye(4)),a);nib.save(volume(np.ones((8,8,8)),np.eye(4)),cov)
  return a,cov,[]
 with patch('mrifree_pet.dicom.convert',side_effect=convert),patch('mrifree_pet.inputs.motion_average',side_effect=average):
  manifest=prepare_inputs(None,tmp_path/'prepared',Path('/unused'),inspected=(meta,[scan]))
 rows=read_manifest(manifest,allow_native_resolution=True)
 row=rows[0]
 assert row['window_start_min']==row['window_end_min']==''
 assert row['nominal_window_start_min']==row['nominal_window_end_min']==''
 assert row['frame_policy']=='four-frame-no-timing'
 assert row['suvr_interpretation']=='timing_unchecked_research_ratio'
 p=Path(row['input_preparation_provenance']);d=json.loads(p.read_text());d['frame_policy']='protocol';p.write_text(json.dumps(d))
 with pytest.raises(PipelineError,match='policy/provenance'):read_manifest(manifest,allow_native_resolution=True)
