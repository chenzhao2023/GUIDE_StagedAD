"""One row per PET: global, regional, regional diagnostics and biomarker fields.

Only exports existing measurements. Never re-registers, calibrates or re-labels.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def read_table(path, allow_empty=False):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f'Missing/duplicate CSV columns: {path}')
        rows = list(reader)
    if (not rows and not allow_empty) or any(None in r or None in r.values() for r in rows):
        raise ValueError(f'Empty/malformed CSV: {path}')
    return fields, rows


def index_rows(rows, name):
    result = {}
    for row in rows:
        key = row.get('image_id', '')
        if not key or key in result:
            raise ValueError(f'Missing/duplicate image_id in {name}')
        result[key] = row
    return result


def equal(a, b):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
        return math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-10)
    except (TypeError, ValueError):
        return False


def identity(source, other):
    for key in ('subject_id', 'session_id', 'image_id', 'scan_date', 'tracer', 'resolution_mm'):
        if key not in source or key not in other or not equal(source[key], other[key]):
            raise ValueError(f'Scan identity mismatch for {source.get("image_id")}: {key}')


def export_features(source_run, regional_dir, output, biomarker_csv=None):
    from .compact import artifact
    source_run, regional_dir, output = [Path(p).resolve() for p in (source_run, regional_dir, output)]
    global_path = artifact(source_run,'measurements.csv')
    regional_path = artifact(regional_dir,'regional_measurements.csv')
    gfields, global_rows = read_table(global_path)
    rfields, regional_rows = read_table(regional_path)
    global_index = index_rows(global_rows, 'global measurements')
    regional_index = index_rows(regional_rows, 'regional measurements')
    if set(global_index) != set(regional_index):
        raise ValueError('Global/regional image ID sets differ; no rows may be silently dropped')
    regional_report = json.loads((artifact(regional_dir,'regional_report.json')).read_text())
    if regional_report['source_measurements_sha256'] != digest(global_path):
        raise ValueError('Regional report does not match source global measurements hash')
    inputs = {str(global_path): digest(global_path), str(regional_path): digest(regional_path),
              str(artifact(regional_dir,'regional_report.json')): digest(artifact(regional_dir,'regional_report.json'))}
    biomarkers = None
    if biomarker_csv:
        biomarker_csv = Path(biomarker_csv).resolve()
        bfields, brows = read_table(biomarker_csv)
        biomarkers = index_rows(brows, 'biomarkers')
        if set(biomarkers) != set(global_index):
            raise ValueError('Biomarker/global image ID sets differ')
        report_path = biomarker_csv.parent/'amyloid_biomarker_report.json'
        report = json.loads(report_path.read_text())
        if report['source_measurements_sha256'] != digest(global_path):
            raise ValueError('Biomarker report/source measurements hash mismatch')
        inputs[str(biomarker_csv)] = digest(biomarker_csv)
        inputs[str(report_path)] = digest(report_path)
    fields, catalog, output_rows = [], {}, []
    def add_field(name, origin, source_column):
        if name not in fields:
            fields.append(name)
            catalog[name] = {'column': name, 'source': origin, 'source_column': source_column}
    global_names = {'suvr':'global_suvr', 'status':'global_processing_status', 'warnings':'global_warnings',
                    'error':'global_error', 'qc_path':'global_qc_path'}
    regional_names = {'status':'regional_processing_status', 'source_status':'regional_source_status',
                      'source_warnings':'regional_source_warnings'}
    for field in gfields:
        add_field(global_names.get(field, field), 'global', field)
    for field in rfields:
        add_field(regional_names.get(field, field), 'regional', field)
    for source in global_rows:
        image_id = source['image_id']
        region = regional_index[image_id]
        identity(source, region)
        # Missing regional global_suvr is legitimate only after regional processing failure.
        if region.get('global_suvr') and not equal(source.get('suvr'), region['global_suvr']):
            raise ValueError(f'Global/regional SUVR mismatch: {image_id}')
        if not region.get('global_suvr') and region.get('status') != 'failed':
            raise ValueError(f'Missing regional global_suvr for a nonfailed scan: {image_id}')
        row = {global_names.get(k,k):v for k,v in source.items()}
        for field, value in region.items():
            name = regional_names.get(field, field)
            if name in row and row[name] and value and not equal(row[name], value):
                raise ValueError(f'Conflicting global/regional field {name}: {image_id}')
            if value or name not in row:
                row[name] = value
        if biomarkers is not None:
            bio = biomarkers[image_id]
            identity(source, bio)
            if not equal(source.get('suvr'), bio.get('global_suvr')):
                raise ValueError(f'Biomarker/global SUVR mismatch: {image_id}')
            for field, value in bio.items():
                if field in row and row[field] and value and not equal(row[field], value):
                    if field not in ('centiloid','centiloid_status'):
                        raise ValueError(f'Conflicting biomarker field {field}: {image_id}')
                add_field(field, 'biomarker', field)
                row[field] = value
                if field in ('centiloid','centiloid_status'):
                    catalog[field] = {'column':field,'source':'biomarker','source_column':field}
        output_rows.append(row)
    # Include regional dispersion, uptake and coverage features in the same wide file.
    long_path = artifact(regional_dir,'regional_long.csv')
    long_feature_count = 0
    if long_path.exists():
        _, details = read_table(long_path, allow_empty=True)
        inputs[str(long_path)] = digest(long_path)
        by_id = {r['image_id']:r for r in output_rows}
        seen = set()
        for detail in details:
            image_id, roi = detail['image_id'], detail['roi']
            if image_id not in by_id or (image_id,roi) in seen:
                raise ValueError('Unknown image ID or duplicate image/ROI in regional_long.csv')
            seen.add((image_id,roi))
            identity(global_index[image_id],detail)
            row = by_id[image_id]
            for key,suffix in [('suvr','SUVR'),('atlas_volume_mm3','ATLAS_VOLUME_MM3')]:
                if roi+'_'+suffix not in row or not equal(row[roi+'_'+suffix],detail.get(key,'')):
                    raise ValueError(f'Regional wide/long measurement mismatch: {image_id}/{roi}/{key}')
            for key in ('suvr_median','suvr_std','uptake_mean','uptake_median','uptake_std','voxel_count',
                        'coverage','nonpositive_fraction','status','warnings'):
                name = roi+'_'+key.upper()
                if name in row:
                    raise ValueError(f'Unexpected diagnostic feature collision: {name}')
                add_field(name,'regional_long',key)
                row[name] = detail.get(key,'')
        expected = {(r['image_id'],c.removesuffix('_SUVR')) for r in output_rows
                    if r.get('regional_processing_status') != 'failed'
                    for c in rfields if c.endswith('_SUVR')}
        if seen != expected:
            raise ValueError('Regional long table does not cover every nonfailed scan/ROI')
        long_feature_count = sum(v['source']=='regional_long' for v in catalog.values())
    # Put the main measurements first; retain every diagnostic and provenance field.
    first = ['subject_id','session_id','image_id','scan_date','tracer','resolution_mm',
             'global_suvr','SUMMARY_SUVR','centiloid','centiloid_status','amyloid_status','amyloid_status_state']
    fields = [k for k in first if k in fields] + [k for k in fields if k not in first]
    filenames = ['pet_all_features.csv','pet_all_features_catalog.csv','pet_all_features_report.json']
    if any((output/name).exists() for name in filenames):
        raise ValueError('Refusing to overwrite existing combined feature outputs')
    output.mkdir(parents=True,exist_ok=True)
    for filename,columns,records in [('pet_all_features.csv',fields,output_rows),
                                    ('pet_all_features_catalog.csv',['column','source','source_column'],[catalog[k] for k in fields])]:
        with (output/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns)
            writer.writeheader();writer.writerows(records)
    report = {'rows':len(output_rows),'columns':len(fields), 'output_csv':str(output/'pet_all_features.csv'),
              'regional_suvr_columns':sum(c.endswith('_SUVR') for c in rfields),
              'regional_diagnostic_columns':long_feature_count,'input_sha256':inputs,
              'semantics':{'global_suvr':'GAAIN cortical target / whole cerebellum',
                           'SUMMARY_SUVR':'Atlas cortical summary / whole cerebellum; different target from global_suvr',
                           '*_ATLAS_VOLUME_MM3':'Fixed atlas support, not individual MRI anatomy',
                           'adni_reference_*':'Imported external reference outcomes, never local computed features'},
              'missing_values':'Preserved as empty; no imputation, inferred labels or calibration',
              'analysis_note':'Diagnostic/status/reference columns are not automatically a machine-learning feature set.'}
    (output/'pet_all_features_report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
