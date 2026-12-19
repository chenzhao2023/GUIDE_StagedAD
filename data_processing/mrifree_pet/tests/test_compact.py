import json

import pytest

from mrifree_pet.compact import artifact, compact_run
from mrifree_pet.features import digest, read_table, export_features
from tests.test_features import fixture, save


def test_compact_merge_preserves_values_and_removes_auxiliary_outputs(tmp_path):
    source,regional,bio=fixture(tmp_path)
    _,original=read_table(regional/'regional_measurements.csv')
    original_global=digest(source/'measurements.csv')
    for name in ['config_resolved.json','preflight.json']:
        (regional/name).write_text('{}')
    (regional/'regional_visual_review.csv').write_text('image_id\nI1\n')
    (regional/'pet_all_features.csv').write_text('old large export')
    report=compact_run(regional,source)
    fields,rows=read_table(regional/'regional_measurements.csv')
    assert len(rows)==1 and len(fields)==len(set(fields))
    assert rows[0]['global_suvr']=='1.5' and rows[0]['SUMMARY_SUVR']=='1.3'
    assert rows[0]['reference_mean']=='2' and rows[0]['CTX_PRECUNEUS_SUVR']=='1.4'
    assert rows[0]['global_status']==rows[0]['regional_status']=='needs_visual_review'
    assert rows[0]['global_warnings']=='timing_unknown'
    assert rows[0]['centiloid']==''
    assert not (regional/'regional_long.csv').exists()
    assert not (regional/'regional_visual_review.csv').exists()
    assert not (regional/'pet_all_features.csv').exists()
    assert digest(artifact(regional,'measurements.csv'))==original_global
    assert read_table(artifact(regional,'regional_measurements.csv'))[1]==original
    assert artifact(regional,'config_resolved.json')==regional/'config_resolved.json'
    assert compact_run(regional,source)==report
    # Detailed exporters still work with original internal source records.
    exported=export_features(regional,regional,tmp_path/'reexport')
    assert exported['rows']==1


def test_bad_match_does_not_remove_any_original_output(tmp_path):
    source,regional,_=fixture(tmp_path)
    _,rows=read_table(regional/'regional_measurements.csv')
    rows[0]['subject_id']='ANOTHER_SUBJECT';save(regional/'regional_measurements.csv',rows)
    before=(regional/'regional_measurements.csv').read_bytes()
    with pytest.raises(ValueError,match='identity mismatch'):
        compact_run(regional,source)
    assert (regional/'regional_measurements.csv').read_bytes()==before
    assert (regional/'regional_long.csv').exists()
    assert not (regional/'.internal').exists()


def test_modified_final_output_is_not_silently_replaced(tmp_path):
    source,regional,_=fixture(tmp_path)
    compact_run(regional,source)
    with (regional/'regional_measurements.csv').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='changed since creation'):
        compact_run(regional,source)


def test_actual_compact_batch_can_be_reused_for_regional_sampling(tmp_path):
    from tests.test_regional import external_phantom,add_phantom_atlas
    from mrifree_pet.pipeline import run
    from mrifree_pet.regional import quantify_run
    cfg,manifest=external_phantom(tmp_path)
    regional_cfg=add_phantom_atlas(cfg)
    out=tmp_path/'compact_batch'
    result=run(regional_cfg,manifest,out,already_normalized=True,compact=True)
    assert result['processed']==1 and result['compact_output']['rows']==1
    assert not (out/'measurements.csv').exists()
    assert not (out/'regional_long.csv').exists()
    assert not (out/'pet_all_features.csv').exists()
    assert (out/'config_resolved.json').exists() and (out/'preflight.json').exists()
    _,merged=read_table(out/'regional_measurements.csv')
    _,raw=read_table(artifact(out,'measurements.csv'))
    assert merged[0]['global_suvr']==raw[0]['suvr']
    fresh=quantify_run(regional_cfg,out,tmp_path/'resampled')
    assert fresh['processed']==1 and fresh['failed']==0
    from mrifree_pet.biomarkers import load_run
    assert load_run(out)[0][0]['image_id']=='DEMO'
