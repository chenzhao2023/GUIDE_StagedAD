import csv
from pathlib import Path
import pytest
from mrifree_pet.inputs import discover,audit_scan
from mrifree_pet.images import PipelineError
from tests.test_inputs import raw_fixture


def write_pair(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def pair():
 return {'pet_scan_id':'I123','subject_id':'001_S_0001','pet_visit':'v01','pet_description':'ADNI Brain PET: Raw AV45',
         'pet_acquisition_date':'2020-01-01','mri_scan_id':'I456','DIAGNOSIS':'CN'}


def test_external_csv_and_scan_root_without_data_copy(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data')
 metadata=tmp_path/'metadata_elsewhere.csv'
 (tmp_path/'raw_data/metadata.csv').rename(metadata)
 found,items=discover(scans_dir=folder.parent,metadata_csv=metadata)
 assert found==metadata.resolve() and len(items)==1
 assert items[0]['dicom_dir']==str(folder.resolve())
 assert audit_scan(items[0])['frame_count']==4


def test_pair_csv_is_normalized_and_duplicate_pairs_process_pet_once(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data')
 p=tmp_path/'pairs.csv';write_pair(p,[pair(),dict(pair(),mri_scan_id='I789')])
 _,items=discover(scans_dir=folder.parent,metadata_csv=p)
 assert len(items)==1 and items[0]['tracer']=='FBP'
 assert items[0]['metadata']['pet_scan_id']=='I123'
 assert items[0]['metadata']['Group']=='CN'
 assert items[0]['metadata']['mri_scan_id']=='I456'
 assert audit_scan(items[0])['frame_count']==4


def test_conflicting_pet_date_in_repeated_pair_rejected(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');p=tmp_path/'pairs.csv'
 write_pair(p,[pair(),dict(pair(),pet_acquisition_date='2020-02-01')])
 with pytest.raises(PipelineError,match='Conflicting PET metadata'):
  discover(scans_dir=folder.parent,metadata_csv=p)


def test_missing_external_image_folder_rejected(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');p=tmp_path/'pairs.csv'
 write_pair(p,[dict(pair(),pet_scan_id='I999')])
 with pytest.raises(PipelineError,match='no matching scan folder'):
  discover(scans_dir=folder.parent,metadata_csv=p)


def test_extra_external_folder_rejected(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');p=tmp_path/'pairs.csv';write_pair(p,[pair()])
 (folder.parent/'I999').mkdir()
 with pytest.raises(PipelineError,match='missing CSV metadata'):
  discover(scans_dir=folder.parent,metadata_csv=p)


def test_explicit_csv_ignores_ambiguity_from_other_csv_files(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');metadata=tmp_path/'raw_data/metadata.csv'
 (metadata.parent/'second.csv').write_bytes(metadata.read_bytes())
 found,items=discover(metadata.parent,metadata_csv=metadata)
 assert found==metadata.resolve() and len(items)==1


def test_original_scanner_description_does_not_require_literal_raw(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');p=tmp_path/'pairs.csv'
 write_pair(p,[dict(pair(),pet_description='PET Brain AV45',pet_type='Original')])
 _,items=discover(scans_dir=folder.parent,metadata_csv=p)
 assert audit_scan(items[0])['frame_count']==4


def test_early_scan_metadata_can_be_matched_but_not_quantified(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');p=tmp_path/'pairs.csv'
 write_pair(p,[dict(pair(),pet_description='ADNI Brain PET: Raw Early AV45')])
 _,items=discover(scans_dir=folder.parent,metadata_csv=p)
 with pytest.raises(PipelineError,match='Early-phase PET'):
  audit_scan(items[0])


def test_unknown_processed_protocol_is_not_assumed_raw(tmp_path):
 folder,_=raw_fixture(tmp_path/'raw_data');p=tmp_path/'pairs.csv'
 write_pair(p,[dict(pair(),pet_description='AV45 Coregistered Averaged',pet_type='Processed')])
 with pytest.raises(PipelineError,match='requires Raw PET'):
  discover(scans_dir=folder.parent,metadata_csv=p)

@pytest.mark.parametrize('description',['BRAIN ADNI2AV45 (AC)','ADNI DYN BRAIN_F18AV45 (AC)','PET Brain AV_45'])
def test_explicit_scanner_tracer_aliases(description):
 from mrifree_pet.tracers import identify_tracer
 assert identify_tracer(description)=='FBP'
