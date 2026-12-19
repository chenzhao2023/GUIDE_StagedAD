import pytest
from mrifree_pet.images import PipelineError
from mrifree_pet.tracers import resolve_tracer

@pytest.mark.parametrize('description',['PET Brain COR ADNI #3','Early 20 minutes - Iter(Brain M','ADNI Brain PET: Raw AV45'])
def test_explicit_fbp_for_uninformative_description(description):
 assert resolve_tracer(description,'FBP')=='FBP'

@pytest.mark.parametrize('description',['Raw FBB','Raw PIB','Raw NAV4694','Raw FDG','Raw AV1451','AV45 FBB'])
def test_explicit_tracer_never_hides_contradictory_metadata(description):
 with pytest.raises(PipelineError,match='conflicts'):resolve_tracer(description,'FBP')


def test_unspecified_tracer_keeps_strict_description_check():
 with pytest.raises(PipelineError):resolve_tracer('PET Brain COR ADNI #3')


def test_dataset_override_in_discovery_and_early_guard(tmp_path):
 from tests.test_inputs import raw_fixture
 from tests.test_external_input_paths import pair,write_pair
 from mrifree_pet.inputs import discover,audit_scan
 folder,_=raw_fixture(tmp_path/'raw');p=tmp_path/'pairs.csv'
 write_pair(p,[dict(pair(),pet_description='PET Brain COR ADNI #3',pet_type='Original')])
 _,items=discover(scans_dir=folder.parent,metadata_csv=p,tracer='FBP')
 assert items[0]['tracer']=='FBP' and items[0]['tracer_selection']=='user_declared'
 assert audit_scan(items[0])['frame_count']==4
 write_pair(p,[dict(pair(),pet_description='Early 20 minutes - Iter(Brain M',pet_type='Original')])
 _,items=discover(scans_dir=folder.parent,metadata_csv=p,tracer='FBP')
 with pytest.raises(PipelineError,match='Early-phase'):audit_scan(items[0])


def test_streaming_reports_conflicting_scan_without_blocking_other_scans(tmp_path):
 import csv
 from pathlib import Path
 from mrifree_pet.streaming import process_stream
 from mrifree_pet.inputs import discover
 from tests.test_inputs import raw_fixture
 from tests.test_external_input_paths import pair,write_pair
 folder,_=raw_fixture(tmp_path/'raw')
 (folder.parent/'I124').mkdir()
 metadata=tmp_path/'pairs.csv'
 write_pair(metadata,[dict(pair(),pet_description='Raw FDG AV45'),dict(pair(),pet_scan_id='I124')])
 # Standalone discovery remains strict.
 with pytest.raises(PipelineError,match='conflicts'):
  discover(scans_dir=folder.parent,metadata_csv=metadata,tracer='FBP')
 report=tmp_path/'audit.csv'
 root=Path(__file__).resolve().parents[1]
 result=process_stream(root,tmp_path,tmp_path/'output',scans_dir=folder.parent,metadata_csv=metadata,tracer='FBP',check_only=True,audit_report=report)
 rows=list(csv.DictReader(report.open()))
 assert result['failed']==2 and len(rows)==2
 assert rows[0]['image_id']=='I123' and rows[0]['eligible']=='False'
 assert 'conflicts' in rows[0]['error']
 assert rows[1]['image_id']=='I124' and 'conflicts' not in rows[1]['error']
