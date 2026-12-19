from pathlib import Path
from unittest.mock import patch
import json
import nibabel as nib
import numpy as np
import pydicom
import pytest
from tests.test_inputs import raw_fixture
from mrifree_pet.inputs import discover,audit_scan,prepare_inputs,motion_average
from mrifree_pet.pipeline import read_manifest
from mrifree_pet.images import volume,PipelineError


@pytest.mark.parametrize('count',[1,2,3,4])
def test_all_available_complete_frame_counts_are_accepted(tmp_path,count):
 folder,_=raw_fixture(tmp_path/'data')
 for p in list(folder.glob('*.dcm')):
  if int(p.name[5])>=count:p.unlink()
 _,items=discover(tmp_path/'data');item={**items[0],'frame_policy':'available-frames-no-timing'}
 item['metadata']['Description']='AV45_EARLY'
 scan=audit_scan(item)
 assert scan['frame_count']==count
 assert scan['timing_verification']=='not_evaluated_available_frames'
 assert scan['dicom_reported_window_start_min'] is None


def test_sixteen_frames_are_kept_not_arbitrarily_selected(tmp_path):
 from pydicom.uid import generate_uid
 folder,_=raw_fixture(tmp_path/'data')
 originals=[pydicom.dcmread(p) for p in sorted(folder.glob('frame0*'))]
 for p in folder.glob('*.dcm'):p.unlink()
 for n in range(16):
  for z,d in enumerate(originals):
   d.SOPInstanceUID=generate_uid();d.file_meta.MediaStorageSOPInstanceUID=d.SOPInstanceUID
   d.FrameReferenceTime=n*15000;d.ActualFrameDuration=15000;d.NumberOfTimeSlices=16;d.AcquisitionTime='125000'
   d.save_as(folder/f'f{n}_slice{z}_I123.dcm',enforce_file_format=True)
 _,items=discover(tmp_path/'data');item={**items[0],'frame_policy':'available-frames-no-timing'}
 item['metadata']['Description']='AV45_EARLY'
 scan=audit_scan(item)
 assert scan['frame_count']==16 and len(scan['frames'])==16


def test_available_manifest_and_missing_slice_checks(tmp_path):
 folder,_=raw_fixture(tmp_path/'data')
 for p in folder.glob('frame3*'):p.unlink()
 meta,items=discover(tmp_path/'data');item={**items[0],'frame_policy':'available-frames-no-timing'}
 scan=audit_scan(item)
 def convert(source,output,executable):
  output.mkdir(parents=True);p=output/'image.nii.gz';nib.save(volume(np.ones((8,8,8)),np.eye(4)),p)
  return {'images':[str(p)]}
 def average(images,durations,output):
  assert len(images)==3
  output.mkdir(parents=True);a=output/'avg.nii.gz';cov=output/'cov.nii.gz'
  nib.save(volume(np.ones((8,8,8)),np.eye(4)),a);nib.save(volume(np.ones((8,8,8)),np.eye(4)),cov)
  return a,cov,[]
 with patch('mrifree_pet.dicom.convert',side_effect=convert),patch('mrifree_pet.inputs.motion_average',side_effect=average):
  manifest=prepare_inputs(None,tmp_path/'prep',Path('/unused'),inspected=(meta,[scan]))
 rows=read_manifest(manifest,allow_native_resolution=True)
 assert rows[0]['frame_count']=='3' and rows[0]['frame_policy']=='available-frames-no-timing'
 assert rows[0]['timing_verification']=='not_evaluated_available_frames'
 assert rows[0]['window_start_min']==rows[0]['nominal_window_start_min']==''
 # An incomplete frame is excluded without synthesizing its missing slice.
 next(folder.glob('frame1*')).unlink()
 recovered=audit_scan(item)
 assert recovered['frame_count']==2 and recovered['dropped_frame_count']==1
 assert len(recovered['source_files'])==23
 assert len(recovered['excluded_frames'][0]['files'])==7


def test_single_frame_average_preserves_original_values(tmp_path):
 data=np.arange(512).reshape(8,8,8).astype(float)
 source=tmp_path/'one.nii.gz';nib.save(volume(data,np.eye(4)),source)
 avg,support,transforms=motion_average([source],[300],tmp_path/'motion')
 assert np.allclose(nib.load(avg).get_fdata(),data)
 assert np.all(nib.load(support).get_fdata()==1) and transforms==[]
