import csv
import json
from pathlib import Path

import numpy as np
import pytest

from mrifree_pet.biomarkers import (agreement, evaluate, fit_candidate, quantify,
                                   write_csv, load_run, adni_reference)
from mrifree_pet.images import PipelineError


def run_fixture(root, count=30, prefix='B', signed=True, timing='verified'):
    root.mkdir()
    assets = {}
    cfg = dict(method_id='test_only_NOT_real_validation', registration={'backend': 'antspy', 'transform': 'SyN'},
               mask_affine_policy='sform', tracer='FBP', min_coverage=.995, max_mask_volume_change=.01)
    for label, key in [('template','template'),('target','target_mask'),('reference','reference_mask')]:
        cfg[key] = str(root / (label + '.nii'))
        assets[label] = {'sha256': label + '_test_hash'}
    (root / 'config_resolved.json').write_text(json.dumps(cfg))
    (root / 'preflight.json').write_text(json.dumps(dict(assets=assets, software={'numpy':'test'})))
    (root / 'run_report.json').write_text(json.dumps(dict(pipeline_version='test')))
    rows=[]; reviews=[]; refs=[]
    for i,cl in enumerate(np.linspace(-10,130,count)):
        row = dict(subject_id=f'{prefix}_S{i}',session_id='base', image_id=f'I{1000+i}',scan_date='2020-01-01',
                   tracer='FBP', resolution_mm='6', registration_backend='antspy', method_id=cfg['method_id'],
                   suvr=str((cl+100)/100),status='needs_visual_review',timing_verification=timing,
                   window_start_min='50',window_end_min='70',target_coverage='1',reference_coverage='1')
        rows.append(row)
        reviews.append(dict(image_id=row['image_id'],decision_pending_pass_fail='pass' if signed else 'pending',
                            reviewer='Test reviewer' if signed else '',notes='synthetic software fixture'))
        refs.append(dict(image_id=row['image_id'],subject_id=row['subject_id'],reference_centiloid=str(cl)))
    write_csv(root/'measurements.csv',list(rows[0]),rows)
    write_csv(root/'visual_review.csv',list(reviews[0]),reviews)
    write_csv(root/'reference.csv',list(refs[0]),refs)
    return root


def test_agreement_detects_bias_despite_perfect_correlation():
    metrics=agreement([0,50,100],[20,70,120])
    assert metrics['r_squared']==pytest.approx(1)
    assert metrics['intercept_cl']==pytest.approx(20)
    assert metrics['mae_cl']==pytest.approx(20)


def test_replication_and_threshold_boundary_and_negative_cl(tmp_path):
    benchmark=run_fixture(tmp_path/'bench')
    report=evaluate(benchmark,benchmark/'reference.csv',100,-100,'synthetic equation',tmp_path/'evidence')
    assert report['status']=='research_replication_passed'
    assert report['clinical_validation'] is False
    app=run_fixture(tmp_path/'app',prefix='INDEPENDENT')
    fields,rows=__import__('mrifree_pet.biomarkers',fromlist=['read_csv']).read_csv(app/'measurements.csv')
    rows[0]['suvr']='.95';rows[1]['suvr']='1.2';rows[2]['suvr']='1.199999'
    write_csv(app/'measurements.csv',fields,rows)
    result=quantify(app,tmp_path/'out',tmp_path/'evidence/centiloid_validation_report.json',20,'test citation','test-only study')
    assert result['local_centiloids_available']==30
    output=list(csv.DictReader((tmp_path/'out/amyloid_biomarkers.csv').open()))
    assert float(output[0]['centiloid'])==pytest.approx(-5)
    assert output[1]['amyloid_status']=='Aβ+'
    assert output[2]['amyloid_status']=='Aβ−'
    with pytest.raises(PipelineError,match='new or empty'):
        quantify(app,tmp_path/'out')


@pytest.mark.parametrize('kwargs,reason', [
    ({'signed':False},'visual_QC'), ({'timing':'protocol_assumed'},'timing_not_verified'),
    ({'count':4},'fewer_than_25')])
def test_unreviewed_unverified_or_tiny_cohort_cannot_validate(tmp_path,kwargs,reason):
    bench=run_fixture(tmp_path/'bench',**kwargs)
    result=evaluate(bench,bench/'reference.csv',100,-100,'test')
    assert result['status']=='replication_not_passed'
    assert any(reason in r for r in result['failures'])


def test_bad_calibration_cannot_be_used_and_no_calibration_stays_blank(tmp_path):
    bench=run_fixture(tmp_path/'bench')
    report=evaluate(bench,bench/'reference.csv',100,-80,'wrong',tmp_path/'bad')
    assert report['status']=='replication_not_passed'
    with pytest.raises(PipelineError,match='did not pass'):
        quantify(bench,tmp_path/'out',tmp_path/'bad/centiloid_validation_report.json')
    result=quantify(bench,tmp_path/'out')
    assert result['local_centiloids_available']==result['local_amyloid_status_available']==0


def test_fingerprint_change_and_reference_tampering_rejected(tmp_path):
    bench=run_fixture(tmp_path/'bench')
    evaluate(bench,bench/'reference.csv',100,-100,'test',tmp_path/'valid')
    app=run_fixture(tmp_path/'app',prefix='APP')
    cfg=json.loads((app/'config_resolved.json').read_text());cfg['registration']['transform']='Affine'
    (app/'config_resolved.json').write_text(json.dumps(cfg))
    with pytest.raises(PipelineError,match='fingerprint mismatch'):
        quantify(app,tmp_path/'out',tmp_path/'valid/centiloid_validation_report.json')
    with (bench/'reference.csv').open('a') as f:f.write('\n')
    with pytest.raises(PipelineError,match='evidence changed'):
        quantify(bench,tmp_path/'out',tmp_path/'valid/centiloid_validation_report.json')


def test_adni_exact_join_preserves_published_values_and_separates_sources(tmp_path):
    bench=run_fixture(tmp_path/'bench',count=3)
    rows,_,_,_=load_run(bench)
    refs=[dict(LONIUID=r['image_id'][1:],PTID=r['subject_id'],SCANDATE=r['scan_date'],TRACER='FBP',
               IMAGE_RESOLUTION='6mm',CENTILOIDS='-4',AMYLOID_STATUS='0',SUMMARY_SUVR='.985',qc_flag='2') for r in rows]
    file=tmp_path/'ADNI.csv';write_csv(file,list(refs[0]),refs)
    quantify(bench,tmp_path/'out',adni_csv=file)
    output=list(csv.DictReader((tmp_path/'out/amyloid_biomarkers.csv').open()))
    assert output[0]['adni_reference_centiloid']=='-4'
    assert output[0]['adni_reference_amyloid_status']=='Aβ−'
    assert output[0]['centiloid']==output[0]['amyloid_status']==''
    refs[0]['PTID']='OTHER_PERSON';write_csv(file,list(refs[0]),refs)
    with pytest.raises(PipelineError,match='mismatch'):
        adni_reference(rows,file)
    refs[0]['PTID']=rows[0]['subject_id'];refs.append(refs[0]);write_csv(file,list(refs[0]),refs)
    with pytest.raises(PipelineError,match='duplicate'):
        adni_reference(rows,file)


def test_no_benchmark_subsets_or_subject_crossovers(tmp_path):
    bench=run_fixture(tmp_path/'bench')
    refs=list(csv.DictReader((bench/'reference.csv').open()))
    write_csv(bench/'reference.csv',list(refs[0]),refs[:-1])
    with pytest.raises(PipelineError,match='exactly the same'):
        evaluate(bench,bench/'reference.csv',100,-100,'test')
    refs[-1]['subject_id']='WRONG';write_csv(bench/'reference.csv',list(refs[0]),refs)
    with pytest.raises(PipelineError,match='ownership mismatch'):
        evaluate(bench,bench/'reference.csv',100,-100,'test')


def test_candidate_inverse_regression_not_validation(tmp_path):
    bench=run_fixture(tmp_path/'bench',count=25)
    refs=list(csv.DictReader((bench/'reference.csv').open()))
    rows=list(csv.DictReader((bench/'measurements.csv').open()))
    # Ten independent YC, fifteen AD; nonzero variation within YC.
    for i,(ref,row) in enumerate(zip(refs,rows)):
        cl=-5+i if i<10 else 60+(i-10)*4
        ref.update(reference_centiloid=str(cl),group='YC' if i<10 else 'AD',age='30' if i<10 else '75')
        row['suvr']=str((cl+100)/100)
    write_csv(bench/'reference.csv',list(refs[0]),refs)
    write_csv(bench/'measurements.csv',list(rows[0]),rows)
    result=fit_candidate(bench,bench/'reference.csv','synthetic standard method',tmp_path/'candidate')
    assert result['equation']['slope']==pytest.approx(100)
    assert result['equation']['intercept']==pytest.approx(-100)
    assert result['young_control_SD_ratio']==pytest.approx(1)
    assert result['status']=='candidate_not_independently_validated'
    with pytest.raises(PipelineError,match='Unsupported calibration report'):
        quantify(bench,tmp_path/'app',tmp_path/'candidate/centiloid_candidate.json')
    with pytest.raises(PipelineError,match='subjects overlap'):
        evaluate(bench,bench/'reference.csv',100,-100,'test',candidate=tmp_path/'candidate/centiloid_candidate.json')


def test_application_qc_scope_and_no_threshold_are_explicit(tmp_path):
    bench=run_fixture(tmp_path/'bench')
    evaluate(bench,bench/'reference.csv',100,-100,'test',tmp_path/'valid')
    app=run_fixture(tmp_path/'app',prefix='APP')
    rows=list(csv.DictReader((app/'measurements.csv').open()))
    rows[0]['suvr']='3.5' # outside benchmark range
    rows[1]['timing_verification']='protocol_assumed'
    write_csv(app/'measurements.csv',list(rows[0]),rows)
    result=quantify(app,tmp_path/'out',tmp_path/'valid/centiloid_validation_report.json')
    assert result['local_centiloids_available']==28
    out=list(csv.DictReader((tmp_path/'out/amyloid_biomarkers.csv').open()))
    assert out[0]['centiloid']==out[1]['centiloid']==''
    assert 'outside_benchmark' in out[0]['withheld_reasons']
    assert out[2]['amyloid_status_state']=='threshold_not_configured'
    assert out[2]['amyloid_status']==''
    with pytest.raises(PipelineError,match='Threshold requires'):
        quantify(app,tmp_path/'other',threshold_cl=20)


def test_reusing_evaluation_subjects_never_produces_application_labels(tmp_path):
    bench=run_fixture(tmp_path/'bench')
    evaluate(bench,bench/'reference.csv',100,-100,'test',tmp_path/'valid')
    result=quantify(bench,tmp_path/'out',tmp_path/'valid/centiloid_validation_report.json',20,'test','test')
    assert result['local_centiloids_available']==result['local_amyloid_status_available']==0


def test_changed_benchmark_config_cannot_bypass_saved_fingerprint(tmp_path):
    bench=run_fixture(tmp_path/'bench')
    evaluate(bench,bench/'reference.csv',100,-100,'test',tmp_path/'valid')
    app=run_fixture(tmp_path/'app',prefix='APP')
    path=bench/'config_resolved.json'
    cfg=json.loads(path.read_text());cfg['registration']['seed']=999
    path.write_text(json.dumps(cfg))
    with pytest.raises(PipelineError,match='recipe changed'):
        quantify(app,tmp_path/'out',tmp_path/'valid/centiloid_validation_report.json')
