import csv,json
from pathlib import Path
from unittest.mock import patch
import pytest
from mrifree_pet.images import PipelineError
from mrifree_pet.tracers import identify_tracer,nominal_window
from mrifree_pet.streaming import publish,process_stream

@pytest.mark.parametrize('description,tracer',[
 ('ADNI Brain PET: Raw AV45','FBP'),('Raw 18F-Florbetapir','FBP'),
 ('ADNI Brain PET: Raw FBB','FBB'),('Raw Florbetaben','FBB'),('Raw NEURACEQ','FBB'),
 ('ADNI Brain PET: Raw 11C-PIB','PIB'),('Raw Pittsburgh compound B','PIB')])
def test_tracer_description(description,tracer):assert identify_tracer(description)==tracer

@pytest.mark.parametrize('description',['Raw AMYLOID','Raw FBB and PIB','Raw FDG','Raw AV1451','Raw AV45 TAU'])
def test_ambiguous_or_wrong_tracer_fails(description):
 with pytest.raises(PipelineError):identify_tracer(description)

def record(image='I1',tracer='FBP'):
 return dict(subject_id='S1',session_id='v01',image_id=image,scan_date='2020-01-01',tracer=tracer,
             global_status='needs_visual_review',regional_status='needs_visual_review',global_suvr='1.2',SUMMARY_SUVR='1.3')

def test_atomic_publish_preserves_old_rows_skips_duplicate_and_rejects_failure(tmp_path):
 p=tmp_path/'regional_measurements.csv';state=tmp_path/'state'
 first=record();assert publish(p,list(first),first,state)
 before=p.read_bytes();second=record('I2','FBB')
 assert publish(p,list(second),second,state)
 assert (state/'primary_before_streaming.csv').read_bytes()==before
 with p.open() as f:rows=list(csv.DictReader(f))
 assert rows==[first,second]
 assert not publish(p,list(first),first,state)
 bad=record('I3');bad['regional_status']='failed'
 with pytest.raises(PipelineError):publish(p,list(bad),bad,state)
 with p.open() as f:assert len(list(csv.DictReader(f)))==2

def test_stream_publishes_scan_one_before_scan_two_and_resumes(tmp_path):
 import mrifree_pet.pipeline as pipe
 from tests.phantom import create_demo
 cfg,_=create_demo(tmp_path/'fixture')
 settings=json.loads(cfg.read_text());settings.update(allow_native_resolution=True,regional={'placeholder':True})
 # The wrapper's resource check is mocked; actual configuration and pipeline are tested below.
 settings['regional']={'atlas':'unused','definitions':'unused'};cfg.write_text(json.dumps(settings))
 items=[record('I1'),record('I2')];meta=tmp_path/'metadata.csv';meta.write_text('test')
 output=tmp_path/'out';primary=output/'regional_measurements.csv'
 def prepare(*args,**kwargs):return Path('/tmp/unused-manifest.csv')
 def run(config,manifest,attempt,**kwargs):
  # At the second full scan, the first result must already be visible on disk.
  second=any('I2_' in p for p in attempt.parts)
  if second:
   with primary.open() as f:assert [r['image_id'] for r in csv.DictReader(f)]==['I1']
  attempt.mkdir(parents=True);row=items[1 if second else 0]
  with (attempt/'regional_measurements.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
  return {'failed':0,'regional_quantification':{'failed':0}}
 with patch('mrifree_pet.inputs.discover',return_value=(meta,items)),patch('mrifree_pet.inputs.audit_scan',side_effect=lambda x:x),patch('mrifree_pet.inputs.prepare_inputs',side_effect=prepare),patch.object(pipe,'check',return_value={}),patch.object(pipe,'run',side_effect=run) as runner:
  result=process_stream(tmp_path,tmp_path,output,config=cfg)
  assert result['processed']==2 and result['failed']==0
  assert runner.call_count==2
  assert process_stream(tmp_path,tmp_path,output,config=cfg)['skipped']==2
  assert runner.call_count==2
  # Simulate crash after completed scan marker but before its publication.
  fields=list(items[0])
  with primary.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow(items[0])
  assert process_stream(tmp_path,tmp_path,output,config=cfg)['processed']==1
  assert runner.call_count==2

def test_identity_collision_aborts_before_processing(tmp_path):
 from mrifree_pet.streaming import validate_identity
 a=record();b=record();b['subject_id']='WRONG'
 with pytest.raises(PipelineError,match='conflicts'):validate_identity(a,b)

@pytest.mark.parametrize('tracer,window',[('FBB',(90,110)),('PIB',(50,70)),('NAV4694',(50,70))])
def test_actual_pipeline_accepts_tracer_and_uses_its_window(tmp_path,tracer,window):
 from tests.phantom import create_demo
 from mrifree_pet.pipeline import run
 cfg,manifest=create_demo(tmp_path/'source')
 settings=json.loads(cfg.read_text());settings['tracer']=tracer;cfg.write_text(json.dumps(settings))
 with manifest.open() as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
 for r in rows:r.update(tracer=tracer,window_start_min=str(window[0]),window_end_min=str(window[1]))
 with manifest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 import shutil
 shutil.copyfile(cfg.parent/'template.nii.gz',cfg.parent/'pet.nii.gz')
 result=run(cfg,manifest,tmp_path/'run',already_normalized=True)
 assert result['failed']==0 and result['processed']==len(rows)
 assert nominal_window(tracer)==window

def test_wrong_template_tracer_rejected(tmp_path):
 from tests.phantom import create_demo
 from mrifree_pet.pipeline import check
 cfg,manifest=create_demo(tmp_path/'source')
 settings=json.loads(cfg.read_text());settings['tracer']='FBB';cfg.write_text(json.dumps(settings))
 with pytest.raises(PipelineError,match='template tracer'):check(cfg,manifest,already_normalized=True)

@pytest.mark.parametrize('tracer,description',[('FBB','ADNI Brain PET: Raw FBB'),('PIB','ADNI Brain PET: Raw PIB')])
def test_raw_discovery_uses_description_and_preserves_reported_clock(tmp_path,tracer,description):
 from tests.test_inputs import raw_fixture
 from mrifree_pet.inputs import inspect_inputs
 data=tmp_path/'data';_,row=raw_fixture(data)
 row['Description']=description
 with (data/'metadata.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
 _,scans=inspect_inputs(data)
 assert scans[0]['tracer']==tracer
 assert scans[0]['dicom_reported_window_start_min']==50
 assert scans[0]['timing_verification']=='dicom_reported_unvalidated'


def test_missing_pib_template_never_falls_back_to_fbp(tmp_path):
 from mrifree_pet.streaming import materialize_config
 cfg={'tracer':'PIB','template':str(tmp_path/'absent_PIB.nii')}
 with pytest.raises(PipelineError,match='PIB requires --pib-template'):
  materialize_config(cfg,tmp_path)


def test_fbb_unknown_timing_requires_fbb_nominal_window(tmp_path):
 from tests.phantom import create_demo
 from mrifree_pet.pipeline import read_manifest
 _,manifest=create_demo(tmp_path/'source')
 with manifest.open() as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
 extra=['timing_verification','nominal_window_start_min','nominal_window_end_min','timing_source']
 rows[0].update(tracer='FBB',window_start_min='',window_end_min='',timing_verification='protocol_assumed',nominal_window_start_min='90',nominal_window_end_min='110',timing_source='FBB nominal protocol; actual unknown')
 with manifest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields+extra);w.writeheader();w.writerows(rows)
 assert read_manifest(manifest,allow_unverified_timing=True)[0]['tracer']=='FBB'
 rows[0].update(nominal_window_start_min='50',nominal_window_end_min='70')
 with manifest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields+extra);w.writeheader();w.writerows(rows)
 with pytest.raises(PipelineError,match='tracer-specific'):read_manifest(manifest,allow_unverified_timing=True)

@pytest.mark.parametrize('description',['Raw 18F-NAV4694','Raw NAV-4694','Raw NAV','Raw AZD4694','Raw Flutafuranol'])
def test_nav_description_aliases(description):
 assert identify_tracer(description)=='NAV4694'
 assert nominal_window('NAV4694')==(50.,70.)

@pytest.mark.parametrize('description',['Raw AV45 NAV4694','Raw NAV4694 PIB','Raw NAV6494'])
def test_nav_ambiguous_and_typo_rejected(description):
 with pytest.raises(PipelineError):identify_tracer(description)

@pytest.mark.parametrize('tracer,flag',[('PIB','pib_template'),('NAV4694','nav_template')])
def test_experimental_candidates_require_explicit_selection(tmp_path,tracer,flag):
 from mrifree_pet.streaming import materialize_config
 asset=tmp_path/'candidate.nii';asset.write_bytes(b'synthetic only')
 cfg={'tracer':tracer,'template':str(asset),'experimental_template':True}
 with pytest.raises(PipelineError,match='unvalidated research candidate'):
  materialize_config(cfg,tmp_path)
 checked=materialize_config(cfg,tmp_path,allow_experimental_templates=True)
 assert json.loads(checked.read_text())['experimental_template'] is True
 checked=materialize_config(cfg,tmp_path,**{flag:asset})
 assert 'experimental_template' not in json.loads(checked.read_text())


def test_nav_config_selection_never_uses_fbp_template(tmp_path):
 from mrifree_pet.streaming import select_configs
 from tests.phantom import create_demo
 cfg,_=create_demo(tmp_path/'source')
 with pytest.raises(PipelineError,match='cannot process NAV4694'):
  select_configs(tmp_path,['NAV4694'],explicit=cfg)


def test_failed_scan_is_logged_and_next_scan_published_then_resume(tmp_path):
 import mrifree_pet.pipeline as pipe
 from contextlib import ExitStack
 from mrifree_pet.streaming import FAILURE_FIELDS
 items=[record('I1'),record('I2'),record('I3')]
 output=tmp_path/'out';primary=output/'regional_measurements.csv'
 template=tmp_path/'template.nii';template.write_bytes(b'fixture')
 cfg={'tracer':'FBP','template':str(template)}
 def audit(item):
  if item['image_id']=='I2':raise PipelineError('bad scan, with comma\nand newline')
  if item['image_id']=='I3':
   with primary.open() as f:assert [r['image_id'] for r in csv.DictReader(f)]==['I1']
   with (output/'failed_scans.csv').open() as f:
    assert list(csv.DictReader(f))[0]['image_id']=='I2'
  return item
 def prepare(*args,**kwargs):return kwargs['inspected'][1][0]
 def run(config,manifest,attempt,**kwargs):
  attempt.mkdir(parents=True)
  with (attempt/'regional_measurements.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(manifest));w.writeheader();w.writerow(manifest)
  return {'failed':0,'regional_quantification':{'failed':0}}
 with ExitStack() as stack:
  stack.enter_context(patch('mrifree_pet.inputs.discover',return_value=(tmp_path/'metadata.csv',items)))
  stack.enter_context(patch('mrifree_pet.streaming.select_configs',return_value={'FBP':(tmp_path/'cfg.json',cfg)}))
  auditor=stack.enter_context(patch('mrifree_pet.inputs.audit_scan',side_effect=audit))
  stack.enter_context(patch('mrifree_pet.inputs.prepare_inputs',side_effect=prepare))
  stack.enter_context(patch.object(pipe,'check',return_value={}))
  runner=stack.enter_context(patch.object(pipe,'run',side_effect=run))
  result=process_stream(tmp_path,tmp_path,output)
  assert result['processed']==2 and result['failed']==1
  with primary.open() as f:assert [r['image_id'] for r in csv.DictReader(f)]==['I1','I3']
  with (output/'failed_scans.csv').open(newline='') as f:
   reader=csv.DictReader(f);rows=list(reader)
   assert reader.fieldnames==list(FAILURE_FIELDS)
   assert rows[0]['stage']=='input_audit'
   assert rows[0]['error']=='bad scan, with comma\nand newline'
  auditor.side_effect=lambda item:item
  result=process_stream(tmp_path,tmp_path,output)
  assert result['processed']==1 and result['skipped']==2 and result['failed']==0
  assert runner.call_count==3
  with primary.open() as f:assert len(list(csv.DictReader(f)))==3
  # The historical failure is preserved even after a successful retry.
  with (output/'failed_scans.csv').open() as f:assert len(list(csv.DictReader(f)))==1
