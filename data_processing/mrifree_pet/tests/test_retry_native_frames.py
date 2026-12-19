import csv,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import nibabel as nib
import pydicom
import pytest
from mrifree_pet.inputs import audit_scan,discover,motion_average
from mrifree_pet.raw_audit import acquisition_check
from mrifree_pet.native_pet import stack_verified_dicom
from mrifree_pet.images import PipelineError
from tests.test_inputs import raw_fixture


def fixture(tmp_path):
 folder,_=raw_fixture(tmp_path/'data')
 return folder,discover(tmp_path/'data')[1][0]


def modify(folder,fn):
 for p in folder.glob('*.dcm'):
  d=pydicom.dcmread(p);fn(p,d);d.save_as(p,enforce_file_format=True)


def test_common_clock_uses_relative_refs_without_claiming_uptake_time(tmp_path):
 folder,item=fixture(tmp_path)
 modify(folder,lambda p,d:setattr(d,'AcquisitionTime','125000'))
 scan=audit_scan(item)
 assert scan['frame_count']==4
 assert scan['timing_verification']=='protocol_assumed'
 assert scan['dicom_reported_window_start_min'] is None
 assert [f['relative_start_seconds'] for f in scan['frames']]==[0,300,600,900]


def test_declared_frame_count_does_not_override_complete_volumes(tmp_path):
 folder,item=fixture(tmp_path)
 modify(folder,lambda p,d:setattr(d,'NumberOfTimeSlices',1 if p.name.startswith('frame0') else 4))
 scan=audit_scan(item)
 assert scan['frame_count']==4 and scan['input_warnings']


def test_two_ten_minute_frames_with_repeated_reference(tmp_path):
 folder,item=fixture(tmp_path)
 for p in list(folder.glob('*.dcm')):
  if p.name.startswith(('frame2','frame3')):p.unlink()
 def change(p,d):
  d.FrameReferenceTime=298421;d.ActualFrameDuration=600000;d.NumberOfTimeSlices=2
  d.AcquisitionTime='125000' if p.name.startswith('frame0') else '130000'
 modify(folder,change)
 scan=audit_scan(item)
 assert scan['frame_count']==2 and scan['frame_grouping']=='acquisition_clock'
 assert scan['dicom_reported_window_end_min']==70


def test_single_twenty_minute_volume(tmp_path):
 folder,item=fixture(tmp_path)
 for p in list(folder.glob('*.dcm')):
  if not p.name.startswith('frame0'):p.unlink()
 modify(folder,lambda p,d:setattr(d,'ActualFrameDuration',1200000))
 assert audit_scan(item)['frame_count']==1


def test_partial_three_frames_and_missing_slice_still_fail(tmp_path):
 folder,item=fixture(tmp_path)
 for p in list(folder.glob('frame3*')):p.unlink()
 with pytest.raises(PipelineError,match='1200'):audit_scan(item)


def test_subframe_reference_jitter_is_not_sixteen_volumes(tmp_path):
 folder,item=fixture(tmp_path)
 def change(p,d):d.FrameReferenceTime=float(d.FrameReferenceTime)+int(p.name.split('slice')[1].split('_')[0])*.01
 modify(folder,change)
 assert audit_scan(item)['frame_count']==4


def test_geometric_stack_preserves_per_slice_scaling_and_world_coordinates(tmp_path):
 folder,item=fixture(tmp_path)
 paths=sorted(folder.glob('frame0*'))
 for p in paths:
  d=pydicom.dcmread(p);z=int(float(d.ImagePositionPatient[2])/2)
  d.RescaleSlope=z+1;d.RescaleIntercept=3;d.StudyTime=f'1200{z:02d}';d.save_as(p,enforce_file_format=True)
 out=stack_verified_dicom(paths,tmp_path/'stack.nii.gz')
 im=nib.load(out)
 assert im.shape==(16,20,8)
 for z in range(8):assert np.allclose(im.get_fdata()[:,:,z],100*(z+1)+3)
 # array index (row 2,column 3,slice 4) -> DICOM LPS (6,4,8) -> RAS (-6,-4,8)
 assert np.allclose(im.affine@np.array([2,3,4,1]),[-6,-4,8,1])
 with pytest.raises(PipelineError,match='irregular'):
  stack_verified_dicom(paths[:3]+paths[4:],tmp_path/'bad.nii.gz')


def test_minor_frame_deadtime_documented_but_overlap_and_missing_minutes_rejected():
 acquisition_check([{'relative_start_seconds':0,'duration_seconds':600},{'relative_start_seconds':606,'duration_seconds':600}])
 for start in [500,650]:
  with pytest.raises(PipelineError):acquisition_check([{'relative_start_seconds':0,'duration_seconds':600},{'relative_start_seconds':start,'duration_seconds':600}])


def test_interfile_never_guesses_affine(tmp_path):
 folder,item=fixture(tmp_path)
 (folder/'unknown.i').write_bytes(b'abc')
 with pytest.raises(PipelineError,match='Interfile requires reviewed conversion'):audit_scan(item)


@pytest.mark.parametrize('description',['Early 20 minutes AV45','ADNI_3D_Brain_ITERATIVE_AV45_EARLY'])
def test_early_phase_stays_excluded(tmp_path,description):
 folder,item=fixture(tmp_path);item['metadata']['Description']=description
 with pytest.raises(PipelineError,match='Early-phase'):audit_scan(item)


def test_retry_selection_and_per_scan_audit_report(tmp_path):
 from mrifree_pet.streaming import process_stream
 items=[dict(image_id='I1',subject_id='S1',tracer='FBP'),dict(image_id='I2',subject_id='S2',tracer='FBP')]
 selection=tmp_path/'failures.csv';selection.write_text('image_id\nI2\nI2\n')
 report=tmp_path/'audit.csv'
 def audit(item):return dict(item,frame_count=2,input_format='DICOM')
 cfg={'tracer':'FBP','template':str(tmp_path/'template.nii')};Path(cfg['template']).write_bytes(b'test')
 with patch('mrifree_pet.inputs.discover',return_value=(tmp_path/'meta.csv',items)),patch('mrifree_pet.inputs.audit_scan',side_effect=audit) as reader,patch('mrifree_pet.streaming.select_configs',return_value={'FBP':(tmp_path/'cfg.json',cfg)}),patch('mrifree_pet.pipeline.check',return_value={'method_id':'test'}):
  result=process_stream(tmp_path,tmp_path,tmp_path/'out',check_only=True,retry_failed_from=selection,audit_report=report)
  assert result['failed']==0 and reader.call_count==1
 with report.open() as f:rows=list(csv.DictReader(f))
 assert len(rows)==1 and rows[0]['image_id']=='I2' and rows[0]['eligible']=='True'


@pytest.mark.parametrize('mutation,message',[
 ('orientation','orientation requires review'),('corrections','attenuation/scatter/decay'),
 ('patient','subject mismatch'),('short','1200')])
def test_ecat_rejects_unknown_orientation_wrong_ownership_corrections_or_duration(tmp_path,mutation,message):
 from mrifree_pet.raw_audit import audit_ecat
 from datetime import datetime,timezone
 path=tmp_path/'scan_I123.v';path.write_bytes(b'fixture')
 header={'patient_id':b'S1','scan_start_time':int(datetime(2020,1,1,tzinfo=timezone.utc).timestamp()),'file_type':7,'num_gates':1,'num_bed_pos':0,'patient_orientation':3,'num_frames':4,'ecat_calibration_factor':1.,'data_units':b'Bq/cc'}
 frames=[{'corrections_applied':2947,'decay_corr_fctr':1.,'scale_factor':1.,'frame_start_time':i*300000,'frame_duration':300000} for i in range(4)]
 if mutation=='orientation':header['patient_orientation']=8
 if mutation=='corrections':frames[0]['corrections_applied']=0
 if mutation=='patient':header['patient_id']=b'OTHER'
 if mutation=='short':frames[-1]['frame_duration']=150000
 class Sub:
  subheaders=frames
  def get_shape(self,n):return (10,10,10)
 class Image:
  shape=(10,10,10,4)
  def get_subheaders(self):return Sub()
  def get_frame_affine(self,n):return np.eye(4)
 im=Image();im.header=header
 item={'subject_id':'S1','image_id':'I123','scan_date':'2020-01-01'}
 with patch('nibabel.ecat.load',return_value=im):
  with pytest.raises(PipelineError,match=message):audit_ecat(item,[path])
