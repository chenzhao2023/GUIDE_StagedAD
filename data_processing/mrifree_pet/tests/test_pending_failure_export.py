import csv
from pathlib import Path
from mrifree_pet.streaming import append_failure_csv,refresh_pending_failures,publish
from tests.test_multitracer_streaming import record


def test_pending_deduplicates_history_and_removes_success_without_mutating_sources(tmp_path):
 history=tmp_path/'failed_scans.csv';primary=tmp_path/'regional_measurements.csv';pending=tmp_path/'pending_failed_scans.csv'
 a,b=record('I1'),record('I2')
 append_failure_csv(history,a,'input_audit',ValueError('first error'))
 append_failure_csv(history,b,'input_audit',ValueError('old error'))
 append_failure_csv(history,b,'input_preparation',ValueError('latest error, with comma\nand newline'))
 history_bytes=history.read_bytes()
 publish(primary,list(a),a,tmp_path/'state');primary_bytes=primary.read_bytes()
 assert refresh_pending_failures(history,primary,pending)==1
 with pending.open(newline='') as f:rows=list(csv.DictReader(f))
 assert [r['image_id'] for r in rows]==['I2']
 assert rows[0]['stage']=='input_preparation' and rows[0]['error']=='latest error, with comma\nand newline'
 assert history.read_bytes()==history_bytes and primary.read_bytes()==primary_bytes
 publish(primary,list(b),b,tmp_path/'state')
 assert refresh_pending_failures(history,primary,pending)==0
 with pending.open() as f:assert list(csv.DictReader(f))==[]
 assert history.read_bytes()==history_bytes


def test_empty_failure_history_produces_header_only_snapshot(tmp_path):
 p=tmp_path/'pending.csv'
 assert refresh_pending_failures(tmp_path/'absent',tmp_path/'missing_results',p)==0
 with p.open() as f:assert list(csv.DictReader(f))==[]


def test_cached_completion_from_other_policy_is_not_silently_reused(tmp_path):
 from contextlib import ExitStack
 from unittest.mock import patch
 import mrifree_pet.pipeline as pipe
 from mrifree_pet.streaming import process_stream
 from mrifree_pet.images import PipelineError
 item=record('I1');template=tmp_path/'template.nii';template.write_bytes(b'fake')
 cfg={'tracer':'FBP','template':str(template)};out=tmp_path/'out'
 def audit(scan):
  if scan['frame_policy']=='four-frame-no-timing':raise PipelineError('requires 4 frames')
  return scan
 def run(config,manifest,attempt,**kwargs):
  attempt.mkdir(parents=True)
  with (attempt/'regional_measurements.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(item));w.writeheader();w.writerow(item)
  return {'failed':0}
 with ExitStack() as stack:
  stack.enter_context(patch('mrifree_pet.inputs.discover',return_value=(tmp_path/'metadata.csv',[item])))
  stack.enter_context(patch('mrifree_pet.streaming.select_configs',return_value={'FBP':(tmp_path/'cfg.json',cfg)}))
  auditor=stack.enter_context(patch('mrifree_pet.inputs.audit_scan',side_effect=audit))
  stack.enter_context(patch('mrifree_pet.inputs.prepare_inputs',return_value=tmp_path/'manifest.csv'))
  stack.enter_context(patch.object(pipe,'check',return_value={}))
  runner=stack.enter_context(patch.object(pipe,'run',side_effect=run))
  assert process_stream(tmp_path,tmp_path,out)['processed']==1
  # A completion exists, but its row was never published (simulated interruption).
  (out/'regional_measurements.csv').unlink()
  result=process_stream(tmp_path,tmp_path,out,frame_policy='four-frame-no-timing')
  assert result['failed']==1 and result['processed']==0 and result['pending_total']==1
  assert runner.call_count==1 and auditor.call_count==2
  assert not (out/'regional_measurements.csv').exists()


def test_counts_with_unequal_exposures_are_normalized_to_rate_before_average(tmp_path):
 import nibabel as nib
 import numpy as np
 from mrifree_pet.images import volume,PipelineError
 from mrifree_pet.native_pet import count_frames_to_rate
 import pytest
 images=[];durations=[100.,200.,300.,400.]
 for i,d in enumerate(durations):
  p=tmp_path/f'counts{i}.nii.gz';nib.save(volume(np.full((4,4,4),3*d),np.diag([2.,2.,2.,1.])),p);images.append(p)
 outputs=count_frames_to_rate(images,durations,tmp_path/'rates')
 for path in outputs:
  image=nib.load(path)
  assert np.allclose(image.get_fdata(),3.)
  assert np.allclose(image.affine,np.diag([2.,2.,2.,1.]))
 assert np.allclose(sum(nib.load(p).get_fdata()*d for p,d in zip(outputs,durations))/sum(durations),3.)
 with pytest.raises(PipelineError,match='positive duration'):count_frames_to_rate(images,[0]*4,tmp_path/'bad')
