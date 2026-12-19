"""Compact presentation: one global+regional CSV, with reusable internal records."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .features import digest, equal, identity, index_rows, read_table


def artifact(run_dir, filename):
    """Read original processing records even after compact presentation is applied."""
    run_dir = Path(run_dir)
    internal = run_dir/'.internal'/filename
    return internal if internal.is_file() else run_dir/filename


def compact_run(run_dir, source_run=None):
    run_dir = Path(run_dir).resolve()
    source_run = Path(source_run).resolve() if source_run else run_dir
    primary = run_dir/'regional_measurements.csv'
    internal = run_dir/'.internal'
    compact_report = internal/'compact_output.json'
    if compact_report.exists():
        report = json.loads(compact_report.read_text())
        if digest(primary) != report['merged_sha256']:
            raise ValueError('Compact CSV changed since creation; refusing another cleanup')
        return report
    gp = artifact(source_run,'measurements.csv')
    rp = artifact(run_dir,'regional_measurements.csv')
    gf, globals_ = read_table(gp)
    rf, regionals = read_table(rp)
    gi, ri = index_rows(globals_,'global'), index_rows(regionals,'regional')
    if gi.keys() != ri.keys():
        raise ValueError('Cannot compact: global/regional scan IDs differ')
    regional_report = json.loads(artifact(run_dir,'regional_report.json').read_text())
    if regional_report['source_measurements_sha256'] != digest(gp):
        raise ValueError('Cannot compact: source global measurements hash mismatch')
    rnames = {'status':'regional_status','source_status':'global_status','source_warnings':'global_warnings'}
    gnames = {'suvr':'global_suvr','status':'global_status','warnings':'global_warnings',
              'error':'global_error','qc_path':'global_qc_path'}
    fields = [rnames.get(k,k) for k in rf]
    for k in gf:
        name = gnames.get(k,k)
        if name not in fields:
            fields.append(name)
    if len(fields) != len(set(fields)):
        raise ValueError('Cannot compact: duplicate output columns')
    rows = []
    for source in globals_:
        row = ri[source['image_id']]
        identity(source,row)
        if row.get('global_suvr') and not equal(source.get('suvr'),row['global_suvr']):
            raise ValueError('Cannot compact: global/regional SUVR mismatch')
        if not row.get('global_suvr') and row.get('status') != 'failed':
            raise ValueError('Cannot compact: nonfailed region record missing global SUVR')
        record = {rnames.get(k,k):v for k,v in row.items()}
        for k,v in source.items():
            name = gnames.get(k,k)
            if record.get(name) and v and not equal(record[name],v):
                raise ValueError(f'Cannot compact: inconsistent {name}')
            if v or name not in record:
                record[name] = v
        rows.append(record)
    first = ['subject_id','session_id','image_id','scan_date','tracer','resolution_mm',
             'global_suvr','SUMMARY_SUVR','global_status','regional_status','global_warnings']
    fields = [k for k in first if k in fields]+[k for k in fields if k not in first]
    # Validate everything before moving/deleting any source. Preserve exact original
    # CSV bytes internally so calibration and image-reuse checks retain their hashes.
    internal.mkdir(exist_ok=True)
    for path,name in [(gp,'measurements.csv'),(rp,'regional_measurements.csv')]:
        target = internal/name
        if target.exists():
            raise ValueError(f'Internal record already exists without completed compact output: {name}')
        shutil.copy2(path,target)
        if digest(path) != digest(target):
            raise ValueError('Internal source copy verification failed')
    import csv
    temp = run_dir/'regional_measurements.csv.compacting'
    with temp.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    check_fields,check_rows=read_table(temp)
    if check_fields != fields or check_rows != [{k:r.get(k,'') for k in fields} for r in rows]:
        raise ValueError('Compact CSV verification failed; original output retained')
    temp.replace(primary)
    for name in ['run_report.json','regional_report.json','visual_review.csv',
                 'regional_definitions_used.json','regional_feature_catalog.csv']:
        path=run_dir/name
        if path.exists():
            if (internal/name).exists():
                raise ValueError(f'Internal metadata collision: {name}')
            path.replace(internal/name)
    unnecessary = ['measurements.csv','pet_all_features.csv','pet_all_features_catalog.csv',
                   'pet_all_features_report.json','regional_long.csv','regional_visual_review.csv']
    removed=[]
    for name in unnecessary:
        path=run_dir/name
        if path.is_file():
            path.unlink();removed.append(name)
    report = {'primary_csv':str(primary),'rows':len(rows),'columns':len(fields),
              'merged_sha256':digest(primary),'source_global_sha256':digest(internal/'measurements.csv'),
              'source_regional_sha256':digest(internal/'regional_measurements.csv'),
              'removed_auxiliary_files':removed,
              'semantics':'global_suvr is GAAIN target / whole cerebellum; SUMMARY_SUVR is atlas cortical summary; fixed atlas volumes are not individual MRI volumes',
              'missing_values':'Unavailable values stay blank; no new SUVR/CL/status calculation'}
    compact_report.write_text(json.dumps(report,indent=2)+'\n')
    return report
