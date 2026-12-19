from pathlib import Path
import csv,json
from unittest.mock import patch
import nibabel as nib
import numpy as np
import pydicom
import pytest
from mrifree_pet.images import PipelineError,volume
from mrifree_pet.inputs import discover,audit_scan,prepare_inputs
from mrifree_pet.interfile import audit_interfile,convert_interfile_frame,determine_dtype
from tests.test_inputs import raw_fixture


def interfile_fixture(tmp_path,explicit=True):
 folder=tmp_path/'I77';folder.mkdir()
 item={'image_id':'I77','subject_id':'001_S_0001','scan_date':'2026-11-16','session_id':'v1','tracer':'FBP','dicom_dir':str(folder),'frame_policy':'available-frames-no-timing','allow_unverified_native_inputs':True,'metadata':{'Description':'Raw AV45'}}
 for n in range(4):
  data=folder/f'raw_frame{n}_I77.i'
  np.full((4,5,6),n+1.,dtype='<f4').ravel(order='F').tofile(data)
  header=f'''!INTERFILE
name of data file := {data.name}
data format := image
number format := float
number of bytes per pixel := 4
number of dimensions := 3
originating system := HRRT
reconstruction method := inki-2006-may-OSEM3D-OP
patient id := 001_S_0001
study date (dd:mm:yryr) := 16:11:2026
matrix size [1] := 4
matrix size [2] := 5
matrix size [3] := 6
scaling factor (mm/pixel) [1] := 1
scaling factor (mm/pixel) [2] := 2
scaling factor (mm/pixel) [3] := 3
norm file used := deidentified
atten file used := deidentified
scatter file used := deidentified
frame := {n}
image duration := 300
image relative start time := {n*300}
calibration unit :=
'''
  if explicit:header+='imagedata byte order := LITTLEENDIAN\n'
  Path(str(data)+'.hdr').write_text(header)
 return folder,item


def test_hrrt_reader_preserves_original_voxels_and_documented_lpi_coordinates(tmp_path):
 folder,item=interfile_fixture(tmp_path)
 scan=audit_scan(item)
 assert scan['frame_count']==4 and scan['input_format']=='HRRT_INTERFILE'
 assert 'unverified' in scan['intensity_status']
 frame=scan['frames'][0];out=convert_interfile_frame(frame,tmp_path/'converted')
 im=nib.load(out)
 assert im.shape==(4,5,6) and nib.aff2axcodes(im.affine)==('L','P','I')
 assert np.all(im.get_fdata()==1.)
 assert np.allclose(im.affine@np.array([1,2,3,1]),[.5,0,-1.5,1])
 assert (tmp_path/'converted/conversion.json').exists()


def test_unverified_native_reader_requires_explicit_selection(tmp_path):
 folder,item=interfile_fixture(tmp_path);item['allow_unverified_native_inputs']=False
 with pytest.raises(PipelineError,match='Interfile requires reviewed conversion'):audit_scan(item)


@pytest.mark.parametrize('old,new,pattern',[
 ('patient id := 001_S_0001','patient id := OTHER','subject mismatch'),
 ('name of data file := raw_frame0_I77.i','name of data file := elsewhere.i','filename mismatch'),
 ('reconstruction method := inki-2006-may-OSEM3D-OP','reconstruction method := UNKNOWN','outside the supported'),
])
def test_hrrt_ownership_pairing_and_format_are_not_guessed(tmp_path,old,new,pattern):
 folder,item=interfile_fixture(tmp_path);p=folder/'raw_frame0_I77.i.hdr';p.write_text(p.read_text().replace(old,new))
 with pytest.raises(PipelineError,match=pattern):audit_scan(item)


def test_endian_evidence_requires_unique_finite_nonnegative_decode(tmp_path):
 data=tmp_path/'payload.i'
 values=np.full(256,0x3f80ff7f,dtype='<u4').view('<f4');values.tofile(data)
 dtype,evidence=determine_dtype(data,{})
 assert dtype=='<f4' and evidence['sample_evidence']['>f4']['nonfinite']>0
 np.zeros(256,dtype='<f4').tofile(data)
 with pytest.raises(PipelineError,match='ambiguous'):determine_dtype(data,{})


def test_hrrt_truncated_file_and_nonfinite_voxels_are_rejected(tmp_path):
 folder,item=interfile_fixture(tmp_path);data=folder/'raw_frame0_I77.i'
 original=data.read_bytes();data.write_bytes(original[:-4])
 with pytest.raises(PipelineError,match='binary length'):audit_scan(item)
 data.write_bytes(original);scan=audit_scan(item)
 a=np.fromfile(data,dtype='<f4');a[12]=np.nan;a.tofile(data)
 with pytest.raises(PipelineError,match='not finite'):convert_interfile_frame(scan['frames'][0],tmp_path/'bad')


def test_spatial_rounding_tolerance_preserves_frame_affines(tmp_path):
 folder,_=raw_fixture(tmp_path/'data')
 for p in folder.glob('frame1*'):
  d=pydicom.dcmread(p);d.ImagePositionPatient=[float(v)+(.004 if i==2 else 0) for i,v in enumerate(d.ImagePositionPatient)];d.save_as(p,enforce_file_format=True)
 item=discover(tmp_path/'data')[1][0]
 scan=audit_scan(item)
 assert scan['frame_count']==4
 assert scan['frames'][1]['files']


def test_incomplete_frame_is_logged_and_all_original_files_stay_fingerprinted(tmp_path):
 folder,_=raw_fixture(tmp_path/'data');next(folder.glob('frame3*')).unlink()
 meta,items=discover(tmp_path/'data');item={**items[0],'frame_policy':'available-frames-no-timing'}
 scan=audit_scan(item)
 assert scan['frame_count']==3 and scan['dropped_frame_count']==1 and scan['file_count']==31
 assert len(scan['excluded_frames'][0]['files'])==7
 def convert(source,output,executable):
  output.mkdir(parents=True);dest=output/'frame.nii.gz';nib.save(volume(np.ones((8,8,8)),np.eye(4)),dest)
  return {'images':[str(dest)]}
 def avg(images,durations,output):
  assert len(images)==3
  output.mkdir(parents=True);a=output/'avg.nii.gz';cov=output/'cov.nii.gz';nib.save(volume(np.ones((8,8,8)),np.eye(4)),a);nib.save(volume(np.ones((8,8,8)),np.eye(4)),cov)
  return a,cov,[]
 with patch('mrifree_pet.dicom.convert',side_effect=convert),patch('mrifree_pet.inputs.motion_average',side_effect=avg):
  manifest=prepare_inputs(None,tmp_path/'prep',Path('/unused'),inspected=(meta,[scan]))
 with manifest.open() as f:row=next(csv.DictReader(f))
 provenance=json.loads(Path(row['input_preparation_provenance']).read_text())
 assert len(provenance['source_file_sha256'])==31
 assert provenance['dropped_frame_count']==1 and row['dropped_frame_count']=='1'


def test_unknown_ecat_orientation_fallback_is_explicit_and_does_not_edit_header(tmp_path):
 from datetime import datetime,timezone
 from mrifree_pet.raw_audit import audit_ecat
 from mrifree_pet.native_pet import convert_ecat_frame
 path=tmp_path/'raw_I77.v';path.write_bytes(b'original source bytes')
 header={'patient_id':b'S1','scan_start_time':int(datetime(2020,1,1,tzinfo=timezone.utc).timestamp()),'file_type':7,'num_gates':1,'num_bed_pos':0,'patient_orientation':8,'num_frames':4,'ecat_calibration_factor':1.,'data_units':b'Bq/cc'}
 frames=[{'corrections_applied':2947,'decay_corr_fctr':1.,'scale_factor':1.,'frame_start_time':i*300000,'frame_duration':300000} for i in range(4)]
 class Sub:
  subheaders=frames
  def get_shape(self,n):return (3,4,5)
 class Image:
  shape=(3,4,5,4)
  def get_subheaders(self):return Sub()
  def get_frame_affine(self,n):return np.eye(4)
  def get_frame(self,n,orientation=None):
   assert orientation=='neurological'
   return np.arange(60,dtype=np.float32).reshape(3,4,5)[::-1,::-1,::-1]
 im=Image();im.header=header
 item={'subject_id':'S1','image_id':'I77','scan_date':'2020-01-01','frame_policy':'available-frames-no-timing'}
 with patch('nibabel.ecat.load',return_value=im):
  with pytest.raises(PipelineError,match='orientation requires review'):audit_ecat(item,[path])
  item['allow_unverified_native_inputs']=True
  scan=audit_ecat(item,[path])
  assert scan['original_ecat_orientation_code']==8 and 'unverified' in scan['orientation_status']
  out=convert_ecat_frame(path,0,tmp_path/'converted',storage_convention_fallback=True)
  assert np.array_equal(nib.load(out).get_fdata(),np.arange(60).reshape(3,4,5)[::-1,::-1,::-1])
 assert header['patient_orientation']==8 and path.read_bytes()==b'original source bytes'


def test_prepare_hrrt_retains_uncertainty_in_manifest_and_hashes_both_files(tmp_path):
 folder,item=interfile_fixture(tmp_path)
 scan=audit_scan(item);meta=tmp_path/'metadata.csv';meta.write_text('retained metadata source')
 def avg(images,durations,output):
  assert len(images)==4 and all(nib.aff2axcodes(nib.load(p).affine)==('L','P','I') for p in images)
  output.mkdir(parents=True);first=nib.load(images[0]);a=output/'avg.nii.gz';cov=output/'support.nii.gz'
  nib.save(volume(np.mean([nib.load(p).get_fdata() for p in images],axis=0),first.affine),a)
  nib.save(volume(np.ones(first.shape),first.affine),cov)
  return a,cov,[]
 with patch('mrifree_pet.inputs.motion_average',side_effect=avg):
  manifest=prepare_inputs(None,tmp_path/'prepared',Path('/unused'),inspected=(meta,[scan]))
 with manifest.open() as f:row=next(csv.DictReader(f))
 assert row['input_format']=='HRRT_INTERFILE'
 assert 'unverified' in row['intensity_status'] and 'LPI' in row['orientation_status']
 record=json.loads(Path(row['input_preparation_provenance']).read_text())
 assert len(record['source_file_sha256'])==8
 assert record['frames'][0]['source_header']['patient id']=='001_S_0001'
 from mrifree_pet.pipeline import read_manifest
 assert read_manifest(manifest,allow_native_resolution=True)[0]['frame_count']=='4'
