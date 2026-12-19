import csv
import json
from pathlib import Path

import numpy as np
import pytest

from mrifree_pet.inputs import discover,audit_scan,inspect_inputs
from mrifree_pet.images import PipelineError,volume


def raw_fixture(root):
    import pydicom
    from pydicom.dataset import FileDataset,FileMetaDataset,Dataset
    from pydicom.uid import ExplicitVRLittleEndian,PositronEmissionTomographyImageStorage,generate_uid
    root.mkdir();folder=root/'ADNI2'/'I123';folder.mkdir(parents=True)
    meta_row={'Image Data ID':'I123','Subject':'001_S_0001','Visit':'v01','Modality':'PET',
              'Description':'ADNI Brain PET: Raw AV45','Acq Date':'1/01/2020','Group':'CN','Sex':'F','Age':'70'}
    with (root/'metadata.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(meta_row));writer.writeheader();writer.writerow(meta_row)
    study,series,frame=generate_uid(),generate_uid(),generate_uid()
    for n in range(4):
        for z in range(8):
            path=folder/f'frame{n}_slice{z}_I123.dcm'
            meta=FileMetaDataset();meta.MediaStorageSOPClassUID=PositronEmissionTomographyImageStorage
            meta.MediaStorageSOPInstanceUID=generate_uid();meta.TransferSyntaxUID=ExplicitVRLittleEndian;meta.ImplementationClassUID=generate_uid()
            ds=FileDataset(str(path),{},file_meta=meta,preamble=b'\0'*128)
            ds.SOPClassUID=meta.MediaStorageSOPClassUID;ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
            ds.StudyInstanceUID=study;ds.SeriesInstanceUID=series;ds.FrameOfReferenceUID=frame
            ds.PatientID='001_S_0001';ds.Modality='PT';ds.StudyDate=ds.AcquisitionDate='20200101'
            ds.AcquisitionTime=['125000','125500','130000','130500'][n]
            ds.NumberOfSlices=8;ds.NumberOfTimeSlices=4;ds.FrameReferenceTime=150000+n*300000
            ds.ActualFrameDuration=300000;ds.Rows=16;ds.Columns=20
            ds.ImagePositionPatient=[0,0,z*2];ds.ImageOrientationPatient=[1,0,0,0,1,0]
            ds.PixelSpacing=[2,2];ds.SliceThickness=2
            ds.CorrectedImage=['ATTN','SCAT','DECY'];ds.DecayCorrection='START';ds.Units='BQML'
            seq=Dataset();seq.RadiopharmaceuticalStartTime='120000';ds.RadiopharmaceuticalInformationSequence=[seq]
            ds.SamplesPerPixel=1;ds.PhotometricInterpretation='MONOCHROME2';ds.BitsAllocated=ds.BitsStored=16;ds.HighBit=15;ds.PixelRepresentation=0
            ds.RescaleSlope=2;ds.RescaleIntercept=0;ds.PixelData=np.full((16,20),100+n,dtype='<u2').tobytes()
            ds.save_as(path,enforce_file_format=True)
    return folder,meta_row


def test_discover_audit_frame_count_and_reported_timing_without_false_verification(tmp_path):
    raw_fixture(tmp_path/'data')
    metadata,scans=inspect_inputs(tmp_path/'data')
    assert metadata.name=='metadata.csv' and len(scans)==1
    scan=scans[0]
    assert scan['frame_count']==4 and scan['file_count']==32
    assert scan['dicom_reported_window_start_min']==50
    assert scan['dicom_reported_window_end_min']==70
    assert scan['timing_verification']=='dicom_reported_unvalidated'
    assert scan['resolution_mm']=='unknown' and scan['resolution_status']=='native_unharmonized'


@pytest.mark.parametrize('tag,value,message',[
    ('PatientID','OTHER','subject or modality mismatch'),
    ('AcquisitionDate','20200102','date mismatch'),
    ('CorrectedImage',['ATTN'],'attenuation/scatter/decay'),
    ('Units','SUV','Mixed raw PET Units'),
])
def test_metadata_ownership_and_quantitative_requirements_rejected(tmp_path,tag,value,message):
    import pydicom
    folder,_=raw_fixture(tmp_path/'data')
    path=next(folder.glob('*.dcm'));d=pydicom.dcmread(path);setattr(d,tag,value);d.save_as(path,enforce_file_format=True)
    with pytest.raises(PipelineError,match=message):inspect_inputs(tmp_path/'data')


def test_missing_slice_and_duplicate_metadata_do_not_silently_skip_scans(tmp_path):
    folder,_=raw_fixture(tmp_path/'data')
    next(folder.glob('*.dcm')).unlink()
    with pytest.raises(PipelineError,match='slice'):
        inspect_inputs(tmp_path/'data')
    csvpath=tmp_path/'data/metadata.csv'
    with csvpath.open() as f:lines=f.readlines()
    csvpath.write_text(''.join(lines+[lines[1]]))
    with pytest.raises(PipelineError,match='duplicate metadata image ID'):
        discover(tmp_path/'data')


def test_folders_without_csv_metadata_or_ambiguous_csv_rejected(tmp_path):
    raw_fixture(tmp_path/'data')
    (tmp_path/'data/ADNI2/I999').mkdir()
    with pytest.raises(PipelineError,match='missing CSV metadata'):
        discover(tmp_path/'data')
    (tmp_path/'data/ADNI2/I999').rmdir()
    (tmp_path/'data/second.csv').write_bytes((tmp_path/'data/metadata.csv').read_bytes())
    with pytest.raises(PipelineError,match='Expected one ADNI metadata CSV'):
        discover(tmp_path/'data')


@pytest.mark.registration
def test_raw_motion_alignment_preserves_weighted_signal_and_support(tmp_path):
    import nibabel as nib
    from tests.phantom import create_demo
    from mrifree_pet.inputs import motion_average
    cfg,_=create_demo(tmp_path/'source')
    image=nib.load(cfg.parent/'template.nii.gz');data=image.get_fdata()
    images=[]
    for n in range(4):
        aff=image.affine.copy()
        frame=np.roll(data,1,axis=0) if n else data
        p=tmp_path/f'frame{n}.nii.gz';nib.save(volume(frame*(n+1),aff),p);images.append(p)
    averaged,support,_=motion_average(images,[300]*4,tmp_path/'motion')
    values=nib.load(averaged).get_fdata();cov=nib.load(support).get_fdata()
    mask=(data>1)&(cov>=.999)
    assert mask.sum()>100
    assert np.mean(np.abs(values[mask]-data[mask]*2.5))<.08
    assert values.shape==data.shape and cov.min()>=0 and cov.max()<=1.00001
    assert np.all(values[cov<.999]==0)


def test_raw_manifest_cannot_be_mislabelled_as_uniform_resolution(tmp_path):
    from tests.phantom import create_demo
    from tests.test_pipeline import edit_manifest
    from mrifree_pet.pipeline import read_manifest
    _,manifest=create_demo(tmp_path/'source')
    edit_manifest(manifest,processing_level='motion_corrected_average_native_resolution',resolution_mm='unknown')
    with pytest.raises(PipelineError,match='explicit native-resolution'):
        read_manifest(manifest)
    with pytest.raises(PipelineError,match='retain unknown native resolution'):
        read_manifest(manifest,allow_native_resolution=True)


def test_raw_prepared_manifest_checks_hashes_and_preserves_unknown_resolution(tmp_path):
    import nibabel as nib
    from tests.phantom import create_demo
    from mrifree_pet.images import sha256
    from mrifree_pet.pipeline import REQUIRED,read_manifest,run
    cfg,_=create_demo(tmp_path/'inputs')
    settings=json.loads(cfg.read_text());settings['allow_native_resolution']=True
    cfg.write_text(json.dumps(settings))
    prep=tmp_path/'batch/.internal/input_preparation';prep.mkdir(parents=True)
    image=nib.load(cfg.parent/'template.nii.gz')
    average=prep/'average.nii.gz';support=prep/'support.nii.gz'
    nib.save(image,average);nib.save(volume(np.ones(image.shape),image.affine),support)
    row=dict(subject_id='TEST',session_id='baseline',image_id='I123',scan_date='2020-01-01',tracer='FBP',
             pet_path=str(average),processing_level='motion_corrected_average_native_resolution',resolution_mm='unknown',
             resolution_status='native_unharmonized',frame_count='4',window_start_min='81',window_end_min='101',
             timing_verification='dicom_reported_unvalidated',native_support_path=str(support),
             input_preparation_provenance=str(prep/'provenance.json'))
    record={k:row[k] for k in ['subject_id','session_id','image_id','scan_date','resolution_status']}
    record.update(frame_count=4,average_sha256=sha256(average),native_support_sha256=sha256(support))
    Path(row['input_preparation_provenance']).write_text(json.dumps(record))
    manifest=prep/'manifest.csv'
    with manifest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    parsed=read_manifest(manifest,allow_native_resolution=True)
    assert parsed[0]['resolution_mm']=='unknown' and parsed[0]['window_start_min']=='81'
    result=run(cfg,manifest,tmp_path/'batch',already_normalized=True,prepared_inputs=True)
    assert result['processed']==1 and result['failed']==0
    with (tmp_path/'batch/measurements.csv').open() as f:measured=next(csv.DictReader(f))
    assert measured['resolution_mm']=='unknown'
    assert 'native_resolution_not_harmonized' in measured['warnings']
    assert 'dicom_reported_window_outside_nominal_50_70' in measured['warnings']
    # Partial motion-correction FOV must survive into final coverage checks.
    mask=nib.load(cfg.parent/'reference.nii.gz').get_fdata()>0
    cov=np.ones(image.shape);cov[mask]=0
    nib.save(volume(cov,image.affine),support)
    with pytest.raises(PipelineError,match='hashes do not match'):
        read_manifest(manifest,allow_native_resolution=True)
    record['native_support_sha256']=sha256(support)
    Path(row['input_preparation_provenance']).write_text(json.dumps(record))
    result=run(cfg,manifest,tmp_path/'cropped',already_normalized=True)
    assert result['failed']==1
