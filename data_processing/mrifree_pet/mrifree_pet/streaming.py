"""Sequential complete-scan processing with atomic publication to one aggregate CSV.

Old runs remain immutable sources; each new scan has its own reusable run directory.
A writer lock, identity checks, recovery from completed runs and atomic replacement
protect aggregate results against duplicate rows and interrupted processing.
"""
from __future__ import annotations
import csv
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .features import read_table, index_rows
from .images import PipelineError
from .tracers import canonical_tracer

IDENTITY=('subject_id','session_id','image_id','scan_date','tracer')
FAILURE_FIELDS=('time_utc','image_id','subject_id','scan_date','tracer','stage','error')

def append_failure_csv(path,item,stage,error):
    """Durable attempt history, written under the stream's exclusive writer lock."""
    path=Path(path)
    if path.exists() and path.stat().st_size:
        with path.open(newline='') as f:
            if next(csv.reader(f),[])!=list(FAILURE_FIELDS):
                raise PipelineError(f'Unexpected failure CSV schema: {path}')
    new=not path.exists() or path.stat().st_size==0
    row={key:item.get(key,'') for key in FAILURE_FIELDS}
    row.update(time_utc=datetime.now(timezone.utc).isoformat(),stage=stage,error=str(error))
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FAILURE_FIELDS)
        if new:writer.writeheader()
        writer.writerow(row);f.flush();os.fsync(f.fileno())


def validate_identity(old,item):
    for key in IDENTITY:
        a,b=str(old.get(key,'')),str(item.get(key,''))
        if key=='tracer':a,b=canonical_tracer(a),canonical_tracer(b)
        if a!=b:raise PipelineError(f'Existing image ID conflicts with input {item["image_id"]}: {key}')

def successful(row):
    return (row.get('global_status') in ('needs_visual_review','measured') and
            row.get('regional_status') in ('needs_visual_review','measured') and bool(row.get('global_suvr')))

def publish(primary, fields, row, state):
    """Replace the CSV only after a complete row validates. Prior values are preserved."""
    primary=Path(primary);state=Path(state);state.mkdir(parents=True,exist_ok=True)
    if primary.exists():
        old_fields,rows=read_table(primary,allow_empty=True)
        indexed=index_rows(rows,'aggregate')
        if row['image_id'] in indexed:
            validate_identity(indexed[row['image_id']],row)
            if successful(indexed[row['image_id']]):return False
            raise PipelineError('Existing failed/incomplete aggregate row requires explicit review before replacement')
        for name in fields:
            if name not in old_fields:old_fields.append(name)
        fields=old_fields
        # Preserve the exact pre-streaming source once, before the first change.
        backup=state/'primary_before_streaming.csv'
        if not backup.exists():
            with backup.open('xb') as f:
                f.write(primary.read_bytes());f.flush();os.fsync(f.fileno())
    else:rows=[]
    if len(fields)!=len(set(fields)) or not set(IDENTITY).issubset(fields):
        raise PipelineError('Invalid aggregate column schema')
    if not successful(row):raise PipelineError('Only complete successful global+regional rows may be published')
    primary.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.regional_measurements.',suffix='.tmp',dir=primary.parent)
    try:
        with os.fdopen(fd,'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows+[row]);f.flush();os.fsync(f.fileno())
        _,check=read_table(Path(tmp));index_rows(check,'new aggregate')
        os.replace(tmp,primary)
        dirfd=os.open(primary.parent,os.O_RDONLY)
        try:os.fsync(dirfd)
        finally:os.close(dirfd)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
    return True

def refresh_pending_failures(failure_csv,primary,destination):
    """Publish latest failures minus completed output IDs; keep history immutable.

    Caller holds the output writer lock. Each failed ID appears at most once.
    """
    latest={}
    if Path(failure_csv).exists():
        fields,rows=read_table(Path(failure_csv),allow_empty=True)
        if fields!=list(FAILURE_FIELDS):
            raise PipelineError('Unexpected failure history schema; pending export refused')
        for row in rows:latest[row['image_id']]=row
    if Path(primary).exists():
        for row in read_table(Path(primary),allow_empty=True)[1]:
            if successful(row):latest.pop(row['image_id'],None)
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.pending_failures.',suffix='.tmp',dir=destination.parent)
    try:
        with os.fdopen(fd,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FAILURE_FIELDS);w.writeheader();w.writerows(latest.values())
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,destination)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
    return len(latest)


def select_configs(root,tracers,explicit=None,pib_template=None,nav_template=None):
    from .pipeline import read_config,check
    configs={}
    for tracer in sorted(set(tracers)):
        path=Path(explicit) if explicit else Path(root)/'configs'/({'FBP':'av45','FBB':'fbb','PIB':'pib','NAV4694':'nav4694'}[tracer]+'_raw_native_regional.json')
        cfg=read_config(path)
        if cfg['tracer']!=tracer:raise PipelineError(f'Config tracer {cfg["tracer"]} cannot process {tracer}')
        if not cfg.get('allow_native_resolution') or 'regional' not in cfg:
            raise PipelineError('Streaming raw input requires native-resolution and regional configuration')
        configs[tracer]=(path,cfg)
    return configs

def process_stream(root,data_dir,output,*,scans_dir=None,metadata_csv=None,tracer=None,config=None,pib_template=None,nav_template=None,allow_experimental_templates=False,check_only=False,retry_failed_from=None,audit_report=None,frame_policy="protocol",allow_unverified_native_inputs=False,allow_unverified_metadata=False):
    from .inputs import discover,audit_scan,prepare_inputs
    from .pipeline import run,check,read_config
    if allow_unverified_metadata and (tracer is None or frame_policy not in ('four-frame-no-timing','available-frames-no-timing')):
        raise PipelineError('Unverified metadata requires an explicit tracer and timing-unchecked frame policy')
    root,output=Path(root).resolve(),Path(output).resolve()
    metadata,items=(discover(data_dir,scans_dir=scans_dir,metadata_csv=metadata_csv,tracer=tracer,defer_tracer_errors=True)
                    if scans_dir is not None or metadata_csv is not None or tracer is not None else discover(data_dir))
    if retry_failed_from is not None:
        with Path(retry_failed_from).open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not reader.fieldnames or 'image_id' not in reader.fieldnames:
                raise PipelineError('Retry CSV requires image_id column')
            selected={r['image_id'].strip() for r in reader if r['image_id'].strip()}
        known={item['image_id'] for item in items}
        if not selected or selected-known:
            raise PipelineError('Empty retry selection or unknown image IDs: '+','.join(sorted(selected-known)))
        items=[item for item in items if item['image_id'] in selected]
        print(f'Retrying {len(items)} unique image IDs from {retry_failed_from}',flush=True)
    if frame_policy not in ('protocol','four-frame-no-timing','available-frames-no-timing'):
        raise PipelineError('Unsupported frame policy')
    items=[{**item,'frame_policy':frame_policy,'allow_unverified_native_inputs':allow_unverified_native_inputs,'allow_unverified_metadata':allow_unverified_metadata} for item in items]
    configs=select_configs(root,[x['tracer'] for x in items],config,pib_template,nav_template)
    primary=output/'regional_measurements.csv'
    if check_only:
        errors=[];counts={};resources={};audit_rows=[]
        for scan_index,item in enumerate(items,1):
            if scan_index==1 or scan_index%25==0:
                print(f"Checking PET [{scan_index}/{len(items)}] {item['image_id']}",flush=True)
            try:
                path,cfg=configs[item['tracer']]
                # Overrides are checked using a run-local config, with absolute assets.
                if item['tracer'] not in resources:
                    with tempfile.TemporaryDirectory(prefix='pet_config_') as temp:
                        cpath=materialize_config(cfg,Path(temp),pib_template,nav_template,allow_experimental_templates)
                        resources[item['tracer']]=check(cpath)['method_id']
                scan=audit_scan(item)
                audit_rows.append({'image_id':item['image_id'],'subject_id':item['subject_id'],'eligible':True,'input_format':scan.get('input_format','DICOM'),'frame_count':scan['frame_count'],'error':''})
                counts[item['tracer']]=counts.get(item['tracer'],0)+1
            except Exception as exc:
                errors.append({'image_id':item['image_id'],'error':str(exc)})
                audit_rows.append({'image_id':item['image_id'],'subject_id':item['subject_id'],'eligible':False,'input_format':'','frame_count':'','error':str(exc)})
        if audit_report is not None:
            report=Path(audit_report);report.parent.mkdir(parents=True,exist_ok=True)
            with report.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['image_id','subject_id','eligible','input_format','frame_count','error']);writer.writeheader();writer.writerows(audit_rows)
                f.flush();os.fsync(f.fileno())
        print(json.dumps({'scans':len(items),'declared_tracer':tracer,'tracers_passed':counts,'resources':resources,'errors':errors,'primary_csv':str(primary)},indent=2))
        return {'processed':0,'skipped':0,'failed':len(errors)}
    output.mkdir(parents=True,exist_ok=True)
    state=output/'.internal/streaming';state.mkdir(parents=True,exist_ok=True)
    with (state/'writer.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise PipelineError('Another streaming writer is using this output') from exc
        # Validate the existing table and *all* overlapping identities before processing.
        existing=index_rows(read_table(primary,allow_empty=True)[1],'aggregate') if primary.exists() else {}
        for item in items:
            if item['image_id'] in existing:validate_identity(existing[item['image_id']],item)
        failure_csv=output/'failed_scans.csv'
        pending_csv=output/'pending_failed_scans.csv'
        summary={'processed':0,'skipped':0,'failed':0,'primary_csv':str(primary),'failure_csv':str(failure_csv),'pending_csv':str(pending_csv),'frame_policy':frame_policy,'allow_unverified_native_inputs':allow_unverified_native_inputs,'allow_unverified_metadata':allow_unverified_metadata}
        summary['pending_total']=refresh_pending_failures(failure_csv,primary,pending_csv)
        for n,item in enumerate(items,1):
            image_id=item['image_id'];done=state/f'{image_id}.completed.json'
            if image_id in existing and successful(existing[image_id]):
                summary['skipped']+=1;print(f'[{n}/{len(items)}] {image_id}: already complete; skipped',flush=True);continue
            reuse_done=done.exists()
            stage='recovery' if reuse_done else 'configuration'
            try:
                if reuse_done:
                    reuse_done=json.loads(done.read_text()).get('frame_policy','protocol')==item.get('frame_policy','protocol') and bool(json.loads(done.read_text()).get('allow_unverified_native_inputs',False))==bool(allow_unverified_native_inputs) and bool(json.loads(done.read_text()).get('allow_unverified_metadata',False))==bool(allow_unverified_metadata)
                    if not reuse_done:stage='configuration'
                if reuse_done:
                    saved=json.loads(done.read_text());scan_run=Path(saved['scan_run'])
                    fp=scan_run/'regional_measurements.csv'
                    if hashlib.sha256(fp.read_bytes()).hexdigest()!=saved['sha256']:
                        raise PipelineError('Completed scan CSV changed; recovery refused')
                    fields,records=read_table(fp)
                    validate_identity(records[0],item)
                else:
                    path,cfg=configs[item['tracer']]
                    # Missing PIB template fails this scan explicitly, not the other tracers.
                    cdir=state/'configs'/f'{image_id}_{uuid.uuid4().hex[:12]}';cdir.mkdir(parents=True,exist_ok=True)
                    cpath=materialize_config(cfg,cdir,pib_template,nav_template,allow_experimental_templates)
                    check(cpath)
                    print(f'[{n}/{len(items)}] {image_id}: {item["tracer"]} preparation + global + regional',flush=True)
                    stage='input_audit'
                    scan=audit_scan(item)
                    attempt=state/'runs'/f'{image_id}_{uuid.uuid4().hex[:12]}'
                    prep=attempt/'.internal/input_preparation'
                    stage='input_preparation'
                    manifest=prepare_inputs(data_dir,prep,root/'tools/dcm2niix/dcm2niix',inspected=(metadata,[scan]))
                    stage='global_and_regional_processing'
                    result=run(cpath,manifest,attempt,compact=True,prepared_inputs=True)
                    if result['failed'] or result.get('regional_quantification',{}).get('failed'):
                        raise PipelineError(f'Global/regional processing failed; inspect {attempt}')
                    scan_run=attempt;fields,records=read_table(attempt/'regional_measurements.csv')
                    if len(records)!=1:raise PipelineError('Expected one completed scan record')
                    saved={'scan_run':str(scan_run),'frame_policy':item.get('frame_policy','protocol'),'allow_unverified_native_inputs':allow_unverified_native_inputs,'allow_unverified_metadata':allow_unverified_metadata,'sha256':hashlib.sha256((scan_run/'regional_measurements.csv').read_bytes()).hexdigest()}
                    atomic_json(done,saved)
                if len(records)!=1:raise PipelineError('Expected one completed scan record')
                validate_identity(records[0],item)
                if records[0].get('frame_policy','protocol')!=item.get('frame_policy','protocol'):
                    raise PipelineError('Completed output frame policy differs from requested policy')
                stage='result_publication'
                publish(primary,fields,records[0],state)
                existing[image_id]=records[0];summary['processed']+=1
                print(f'[{n}/{len(items)}] {image_id}: row saved to {primary}',flush=True)
            except Exception as exc:
                summary['failed']+=1
                append_failure_csv(failure_csv,item,stage,exc)
                with (state/'failures.jsonl').open('a') as f:
                    f.write(json.dumps({'image_id':image_id,'tracer':item['tracer'],'frame_policy':frame_policy,'time':datetime.now(timezone.utc).isoformat(),'error':str(exc),'traceback':traceback.format_exc()})+'\n');f.flush();os.fsync(f.fileno())
                print(f'[{n}/{len(items)}] {image_id}: FAILED: {exc}',flush=True)
            summary['pending_total']=refresh_pending_failures(failure_csv,primary,pending_csv)
            atomic_json(state/'progress.json',summary)
        atomic_json(state/'progress.json',summary)
        return summary

def atomic_json(path,value):
    tmp=path.with_suffix('.writing')
    with tmp.open('w') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def materialize_config(cfg,folder,pib_template=None,nav_template=None,allow_experimental_templates=False):
    cfg=json.loads(json.dumps(cfg))
    explicit_override=(cfg['tracer']=='PIB' and pib_template) or (cfg['tracer']=='NAV4694' and nav_template)
    if explicit_override:
        cfg.pop('template_sha256',None)
        cfg.pop('template_source_record',None)
        cfg.pop('experimental_template',None)
        cfg.pop('template_candidate_provenance',None)
    if cfg.get('experimental_template') and not allow_experimental_templates:
        raise PipelineError(f'{cfg["tracer"]} bundled template is an unvalidated research candidate. Use --allow-experimental-templates for an exploratory NAV4694 run, or supply a verified --nav-template.')
    if cfg['tracer']=='PIB' and pib_template:
        cfg['template']=str(Path(pib_template).resolve());cfg['template_source']='User-supplied PIB MNI PET template; not a rPOP PIB asset'
    if cfg['tracer']=='NAV4694' and nav_template:
        cfg['template']=str(Path(nav_template).resolve());cfg['template_source']='User-supplied NAV4694 MNI PET template; provenance/validation required'
    template=Path(cfg['template'])
    if not template.is_file():
        flag={'PIB':'--pib-template','NAV4694':'--nav-template'}.get(cfg['tracer'])
        detail=f'{cfg["tracer"]} requires {flag} PATH; no verified default asset is installed.' if flag else 'Restore the documented tracer-specific template.'
        raise PipelineError(f'{cfg["tracer"]} template not found: {template}. {detail}')
    # The pipeline records full asset geometry/sha256 in per-scan provenance.
    path=Path(folder)/f'{cfg["tracer"].lower()}_resolved.json'
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    return path
