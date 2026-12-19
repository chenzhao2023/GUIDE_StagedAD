import csv
import json

import pytest

from mrifree_pet.features import digest, export_features, read_table


def save(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def fixture(tmp_path):
    source=tmp_path/'global';regional=tmp_path/'regional';bio=tmp_path/'bio'
    source.mkdir();regional.mkdir();bio.mkdir()
    ids=dict(subject_id='S1',session_id='baseline',image_id='I1',scan_date='2020-01-01',tracer='FBP',resolution_mm='6')
    save(source/'measurements.csv',[dict(ids,suvr='1.5',status='needs_visual_review',warnings='timing_unknown',
                                       centiloid='',centiloid_status='not_calibrated',reference_mean='2',target_coverage='1')])
    save(regional/'regional_measurements.csv',[dict(ids,global_suvr='1.5',SUMMARY_SUVR='1.3',SUMMARY_ATLAS_VOLUME_MM3='80',
                 CTX_PRECUNEUS_SUVR='1.4',CTX_PRECUNEUS_ATLAS_VOLUME_MM3='16',atlas_id='TEST',
                 centiloid='',centiloid_status='not_calibrated',status='needs_visual_review')])
    (regional/'regional_report.json').write_text(json.dumps({'source_measurements_sha256':digest(source/'measurements.csv')}))
    details=[]
    for roi,suvr,size in [('SUMMARY','1.3','80'),('CTX_PRECUNEUS','1.4','16')]:
        details.append(dict(ids,roi=roi,suvr=suvr,atlas_volume_mm3=size,suvr_median='1.2',suvr_std='.2',
                            uptake_mean='2.6',uptake_median='2.4',uptake_std='.4',voxel_count='10',coverage='1',
                            nonpositive_fraction='0',status='measured_needs_visual_review',warnings='test_warning'))
    save(regional/'regional_long.csv',details)
    save(bio/'amyloid_biomarkers.csv',[dict(ids,global_suvr='1.5',centiloid='',centiloid_status='not_calibrated',
                                         amyloid_status='',adni_reference_centiloid='10',adni_reference_amyloid_status='Aβ−')])
    (bio/'amyloid_biomarker_report.json').write_text(json.dumps({'source_measurements_sha256':digest(source/'measurements.csv')}))
    return source,regional,bio


def test_combines_all_sources_without_losing_values_or_conflating_targets(tmp_path):
    source,regional,bio=fixture(tmp_path)
    report=export_features(source,regional,tmp_path/'out',bio/'amyloid_biomarkers.csv')
    fields,rows=read_table(tmp_path/'out/pet_all_features.csv')
    row=rows[0]
    assert report['rows']==1 and len(fields)==len(set(fields))
    assert row['global_suvr']=='1.5' and row['SUMMARY_SUVR']=='1.3'
    assert 'suvr' not in fields and 'status' not in fields
    assert row['global_processing_status']==row['regional_processing_status']=='needs_visual_review'
    assert row['CTX_PRECUNEUS_SUVR']=='1.4' and row['SUMMARY_UPTAKE_STD']=='.4'
    assert row['centiloid']==row['amyloid_status']==''
    assert row['adni_reference_centiloid']=='10'
    assert report['regional_diagnostic_columns']==20
    with pytest.raises(ValueError,match='overwrite'):
        export_features(source,regional,tmp_path/'out')


@pytest.mark.parametrize('change,error',[
    ({'subject_id':'OTHER'},'identity mismatch'),
    ({'session_id':'OTHER_VISIT'},'identity mismatch'),
    ({'global_suvr':'1.6'},'SUVR mismatch'),
    ({'image_id':'I_OTHER'},'ID sets differ'),
])
def test_rejects_wrong_identity_or_measurements_before_writing(tmp_path,change,error):
    source,regional,bio=fixture(tmp_path)
    _,rows=read_table(regional/'regional_measurements.csv');rows[0].update(change)
    save(regional/'regional_measurements.csv',rows)
    with pytest.raises(ValueError,match=error):
        export_features(source,regional,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_stale_provenance_and_incomplete_or_conflicting_long_tables_rejected(tmp_path):
    source,regional,bio=fixture(tmp_path)
    (regional/'regional_report.json').write_text(json.dumps({'source_measurements_sha256':'wrong'}))
    with pytest.raises(ValueError,match='hash'):
        export_features(source,regional,tmp_path/'out')
    (regional/'regional_report.json').write_text(json.dumps({'source_measurements_sha256':digest(source/'measurements.csv')}))
    _,rows=read_table(regional/'regional_long.csv');save(regional/'regional_long.csv',rows[:1])
    with pytest.raises(ValueError,match='every nonfailed'):
        export_features(source,regional,tmp_path/'out')
    rows[0]['suvr']='99';save(regional/'regional_long.csv',rows)
    with pytest.raises(ValueError,match='wide/long measurement mismatch'):
        export_features(source,regional,tmp_path/'out')


def test_unavailable_regions_remain_blank_and_status_preserved(tmp_path):
    source,regional,bio=fixture(tmp_path)
    _,rows=read_table(regional/'regional_measurements.csv')
    rows[0].update(MISSING_SUVR='',MISSING_ATLAS_VOLUME_MM3='')
    save(regional/'regional_measurements.csv',rows)
    _,details=read_table(regional/'regional_long.csv')
    details.append(dict(details[0],roi='MISSING',suvr='',atlas_volume_mm3='',status='validated_mask_required',
                        suvr_median='',suvr_std='',uptake_mean='',uptake_median='',uptake_std='',voxel_count='',
                        coverage='',nonpositive_fraction=''))
    save(regional/'regional_long.csv',details)
    export_features(source,regional,tmp_path/'out')
    _,rows=read_table(tmp_path/'out/pet_all_features.csv')
    assert rows[0]['MISSING_SUVR']=='' and rows[0]['MISSING_STATUS']=='validated_mask_required'
