"""Discover ADNI CSV + raw PET folders, verify ownership, prepare a 3D average.

Raw native resolution remains unknown/unharmonized. No nominal 6-mm label,
SUV conversion, tracer inference from diagnosis, or Centiloid calibration.
"""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import nibabel as nib
import numpy as np

from .images import PipelineError, load_volume, sha256, volume
from .tracers import identify_tracer, nominal_window, resolve_tracer


def scan_date(value):
    for fmt in ('%m/%d/%Y','%Y-%m-%d','%Y%m%d'):
        try:
            return datetime.strptime(value.strip(),fmt).date()
        except ValueError:
            pass
    raise PipelineError(f'Invalid acquisition date: {value}')


def dicom_datetime(date, time):
    clock=str(time).split('.')
    result=datetime.strptime(str(date)+clock[0].ljust(6,'0'),'%Y%m%d%H%M%S')
    if len(clock)>1:result+=timedelta(microseconds=int(clock[1][:6].ljust(6,'0')))
    return result


ADNI_COLUMNS={'Image Data ID','Subject','Visit','Modality','Description','Acq Date'}
PAIR_COLUMNS={'pet_scan_id','subject_id','pet_visit','pet_description','pet_acquisition_date'}


def discover(data_dir=None, *, scans_dir=None, metadata_csv=None, tracer=None, defer_tracer_errors=False):
    """Read an explicit external CSV/root, or preserve data-directory discovery.

    Supports ADNI export rows and this project's PET-MRI pair-list schema.
    Repeated pair rows for one PET are accepted only when PET metadata agrees.
    """
    if scans_dir is None and data_dir is None:
        raise PipelineError('A scan directory is required')
    scan_root=Path(scans_dir if scans_dir is not None else data_dir).expanduser().resolve()
    if not scan_root.is_dir():
        raise PipelineError(f'Scan directory not found: {scan_root}')
    if metadata_csv is None:
        csv_root=Path(data_dir).expanduser().resolve() if data_dir is not None else scan_root
        candidates=[]
        for path in sorted(csv_root.glob('*.csv')):
            with path.open(newline='',encoding='utf-8-sig') as f:
                columns=set(csv.DictReader(f).fieldnames or [])
            if ADNI_COLUMNS.issubset(columns) or PAIR_COLUMNS.issubset(columns):
                candidates.append(path)
        if len(candidates)!=1:
            raise PipelineError(f'Expected one ADNI metadata CSV in {csv_root}, found {len(candidates)}; use --metadata-csv')
        metadata=candidates[0]
    else:
        metadata=Path(metadata_csv).expanduser().resolve()
    with metadata.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        if not columns or len(columns)!=len(set(columns)):
            raise PipelineError('Missing or duplicate metadata columns')
        raw_rows=list(reader)
    if not raw_rows or any(None in r or None in r.values() for r in raw_rows):
        raise PipelineError('Empty/malformed input metadata CSV')
    if ADNI_COLUMNS.issubset(columns):
        rows=raw_rows
    elif PAIR_COLUMNS.issubset(columns):
        rows=[];pet_records={}
        for source in raw_rows:
            row=dict(source)
            row.update({'Image Data ID':source['pet_scan_id'],'Subject':source['subject_id'],
                        'Visit':source['pet_visit'],'Description':source['pet_description'],
                        'Acq Date':source['pet_acquisition_date'],'Modality':'PET',
                        'Group':source.get('DIAGNOSIS','')})
            identity=tuple(row[k].strip() for k in sorted(ADNI_COLUMNS))+ (row['Group'].strip(),)
            image_id=row['Image Data ID'].strip()
            if image_id in pet_records:
                if pet_records[image_id]!=identity:
                    raise PipelineError(f'Conflicting PET metadata in pair CSV: {image_id}')
                continue
            pet_records[image_id]=identity;rows.append(row)
    else:
        raise PipelineError('Unsupported CSV schema: supply an ADNI image export or PET-MRI pair list with pet_scan_id and PET visit/date/description fields')
    folders={}
    # Stop descending at image-ID directories: discovery need not inspect every slice.
    for directory,dirs,_ in os.walk(scan_root,followlinks=False):
        path=Path(directory)
        if re.fullmatch(r'I\d+',path.name):
            if path.is_symlink():
                raise PipelineError(f'Symlink image folder not accepted: {path}')
            if path.name in folders:
                raise PipelineError(f'Duplicate image-ID folders: {path.name}')
            folders[path.name]=path.resolve();dirs[:]=[]
        else:
            for name in dirs:
                if re.fullmatch(r'I\d+',name) and (path/name).is_symlink():
                    raise PipelineError(f'Symlink image folder not accepted: {path/name}')
    seen=set();inputs=[]
    for row in rows:
        image_id=row['Image Data ID'].strip()
        if not re.fullmatch(r'I\d+',image_id) or image_id in seen:
            raise PipelineError(f'Invalid/duplicate metadata image ID: {image_id}')
        seen.add(image_id)
        for key in ('Subject','Visit'):
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,60}',row[key].strip()):
                raise PipelineError(f'Unsafe or missing {key}: {image_id}')
        is_original=str(row.get('Type',row.get('pet_type',''))).strip().upper()=='ORIGINAL'
        if row['Modality'].strip().upper()!='PET' or ('RAW' not in row['Description'].upper() and not is_original):
            raise PipelineError(f'This input adapter requires Raw PET or Original PET with DICOM frame validation: {image_id}')
        tracer_error=None
        try:
            selected_tracer=resolve_tracer(row['Description'],tracer)
        except PipelineError as exc:
            if not defer_tracer_errors or tracer is None:
                raise
            # Keep contradictory scans in the inventory so streaming reports a
            # per-scan failure. This declaration never authorizes quantification.
            from .tracers import canonical_tracer
            selected_tracer=canonical_tracer(tracer)
            tracer_error=str(exc)
        if image_id not in folders:
            raise PipelineError(f'Metadata image has no matching scan folder: {image_id}')
        inputs.append({'tracer':selected_tracer,'tracer_selection':'user_declared' if tracer else 'description','image_id':image_id,'subject_id':row['Subject'].strip(),'session_id':row['Visit'].strip(),
                       'scan_date':scan_date(row['Acq Date']).isoformat(),'dicom_dir':str(folders[image_id]),'metadata':row})
        if tracer_error:
            inputs[-1]['tracer_error']=tracer_error
    extra=set(folders)-seen
    if extra:
        raise PipelineError('Scan folders missing CSV metadata: '+','.join(sorted(extra)))
    return metadata,inputs


def _audit_scan(item):
    from .raw_audit import audit_raw
    return audit_raw(item)


def audit_scan(item):
    unchecked=item.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing')
    if item.get('allow_unverified_metadata') and (not unchecked or item.get('tracer_selection')!='user_declared'):
        raise PipelineError('Unverified metadata requires an explicit tracer and timing-unchecked frame policy')
    if item.get('tracer_error') and not item.get('allow_unverified_metadata'):
        raise PipelineError(item['tracer_error'])
    if item.get('frame_policy') not in ('four-frame-no-timing','available-frames-no-timing') and re.search(r'(?<![A-Za-z])EARLY(?![A-Za-z])',item['metadata']['Description'],re.I):
        raise PipelineError(f'Early-phase PET is not supported for late-phase amyloid SUVR: {item["image_id"]}')
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Invalid value for VR UI.*",category=UserWarning)
        scan=_audit_scan(item)
    conflicts=list(scan.get('metadata_warnings',[]))
    if item.get('tracer_error'):
        conflicts.append('User-declared tracer retained despite source description conflict: '+item['tracer_error'])
        scan['tracer_selection']='user_declared_conflict_unverified'
    scan['metadata_status']='conflict_unverified_research' if conflicts else 'source_metadata_checked'
    scan['metadata_warnings']='; '.join(conflicts)
    scan['input_warnings']=scan.get('input_warnings',[])+conflicts
    return scan


def inspect_inputs(data_dir):
    metadata,items=discover(data_dir)
    scans=[audit_scan(item) for item in items]
    return metadata,scans


def motion_average(images, durations, output):
    """Rigidly align each 3D frame to frame 0, preserve unscaled uptake and FOV."""
    if not images or len(images)!=len(durations) or not np.isfinite(durations).all() or min(durations)<=0:
        raise PipelineError('Motion averaging requires matching images and finite positive durations')
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS']='1'
    import ants
    from ants.config import set_ants_deterministic
    set_ants_deterministic(False,seed_value=2026)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frames=[load_volume(Path(p))[0] for p in images]
    fixed=ants.image_read(str(images[0]))
    support=np.ones(frames[0].shape,dtype=np.float32)
    total=frames[0].get_fdata()*durations[0]
    transforms=[]
    for index,(path,image,duration) in enumerate(zip(images[1:],frames[1:],durations[1:]),1):
        if image.shape!=frames[0].shape or not np.allclose(image.affine[:3,:3],frames[0].affine[:3,:3],atol=1e-4,rtol=0) or not np.allclose(image.affine[:3,3],frames[0].affine[:3,3],atol=.01,rtol=0):
            raise PipelineError('Raw frame grids differ before motion correction')
        moving=ants.image_read(str(path))
        def fit_copy(im):
            data=im.numpy();positive=data[data>0]
            if positive.size<100:
                raise PipelineError('Insufficient signal for raw PET motion correction')
            return im.new_image_like(np.clip(data/np.percentile(positive,99.5),0,1).astype(np.float32))
        fit=ants.registration(fixed=fit_copy(fixed),moving=fit_copy(moving),type_of_transform='Rigid',
                              outprefix=str(output/f'frame_{index}_'),aff_metric='mattes',
                              aff_iterations=(500,250,100,50),aff_shrink_factors=(6,4,2,1),aff_smoothing_sigmas=(3,2,1,0),verbose=False)
        warped=ants.apply_transforms(fixed=fixed,moving=moving,transformlist=fit['fwdtransforms'],interpolator='linear',defaultvalue=0)
        cov=ants.apply_transforms(fixed=fixed,moving=moving.new_image_like(np.ones(moving.shape,dtype=np.float32)),
                                  transformlist=fit['fwdtransforms'],interpolator='linear',defaultvalue=0)
        wp=output/f'aligned_frame_{index}.nii.gz';cp=output/f'coverage_frame_{index}.nii.gz'
        ants.image_write(warped,str(wp));ants.image_write(cov,str(cp))
        total+=nib.load(wp).get_fdata()*duration
        support=np.minimum(support,nib.load(cp).get_fdata())
        transforms.append([str(p) for p in fit['fwdtransforms']])
    averaged=total/sum(durations)
    averaged[support<.999]=0
    average_path=output/'pet_average.nii.gz';support_path=output/'native_support.nii.gz'
    nib.save(volume(averaged,frames[0].affine),average_path)
    nib.save(volume(support,frames[0].affine),support_path)
    return average_path,support_path,transforms


def prepare_inputs(data_dir, output, executable, *, inspected=None):
    """Create run-local inputs and manifest; never change original data files."""
    from .dicom import convert
    metadata,scans=inspected if inspected is not None else inspect_inputs(data_dir)
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise PipelineError('Input preparation output must be new/empty')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for index,scan in enumerate(scans,1):
        print(f'Preparing raw PET [{index}/{len(scans)}] {scan["image_id"]}: {scan["frame_count"]} frames',flush=True)
        case=output/scan['image_id'];case.mkdir()
        images=[]
        for number,frame in enumerate(scan['frames']):
            if scan.get('input_format')=='HRRT_INTERFILE':
                from .interfile import convert_interfile_frame
                images.append(convert_interfile_frame(frame,case/f'frame_{number}'))
            elif scan.get('input_format')=='ECAT7':
                from .native_pet import convert_ecat_frame
                images.append(convert_ecat_frame(Path(frame['files'][0]),frame['ecat_index'],case/f'frame_{number}',storage_convention_fallback=scan.get('orientation_status','').startswith('ECAT_LPI_fallback')))
            else:
                with tempfile.TemporaryDirectory(prefix='adni_frame_') as tmp:
                    folder=Path(tmp)
                    for filename in frame['files']:
                        p=Path(filename);(folder/p.name).symlink_to(p)
                    try:
                        report=convert(folder,case/f'frame_{number}',Path(executable))
                        images.append(Path(report['images'][0]))
                    except PipelineError as exc:
                        from .native_pet import stack_verified_dicom
                        images.append(stack_verified_dicom(frame['files'],case/f'frame_{number}'/'audited_stack.nii.gz',reason=str(exc)))
        durations=[f['duration_seconds'] for f in scan['frames']]
        if any(d is None or not np.isfinite(d) or d<=0 for d in durations):
            if scan.get('frame_policy') not in ('four-frame-no-timing','available-frames-no-timing'):raise PipelineError('Missing frame duration')
            durations=[1.0]*len(images)
        weight_basis='recorded durations' if all(f.get('duration_seconds') for f in scan['frames']) else 'equal frame weights; duration unavailable'
        if scan.get('requires_count_rate_normalization'):
            from .native_pet import count_frames_to_rate
            images=count_frames_to_rate(images,durations,case/'count_rate')
        average,support,transforms=motion_average(images,durations,case/'motion')
        # Fingerprint every original file; preserve exact CSV row in provenance.
        source_files=scan.get('source_files',[p for frame in scan['frames'] for p in frame['files']])
        hashes={p:sha256(Path(p)) for p in source_files}
        record={**scan,'source_dicom_sha256':hashes,'source_file_sha256':hashes,'metadata_csv':str(metadata),'metadata_csv_sha256':sha256(metadata),
                'average_sha256':sha256(average),'native_support_sha256':sha256(support),
                'motion_transforms':transforms,'averaging':weight_basis+' after rigid alignment to first frame',
                'smoothing':'none; effective native PET resolution unknown; not ADNI uniform-resolution preprocessing'}
        provenance=case/'input_provenance.json';provenance.write_text(json.dumps(record,indent=2)+'\n')
        row={k:scan[k] for k in ['subject_id','session_id','image_id','scan_date','resolution_mm','timing_verification','resolution_status','frame_count','source_units']}
        row.update(metadata_status=scan.get('metadata_status','source_metadata_checked'),metadata_warnings=scan.get('metadata_warnings',''),native_input_status=scan.get('native_input_status','audited_native'),orientation_status=scan.get('orientation_status','DICOM_header_geometry'),intensity_status=scan.get('intensity_status','rescaled_units_and_corrections_checked'),dropped_frame_count=scan.get('dropped_frame_count',0),prepared_units=scan.get('prepared_units',scan['source_units']),frame_policy=scan.get('frame_policy','protocol'),suvr_interpretation=('timing_unchecked_research_ratio' if scan.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing') else 'research_suvr_unvalidated'),input_format=scan.get('input_format','DICOM'),pet_path=str(average),native_support_path=str(support),input_preparation_provenance=str(provenance),
                   tracer=scan.get('tracer','FBP'),processing_level='motion_corrected_average_native_resolution',
                   window_start_min='' if scan['dicom_reported_window_start_min'] is None else scan['dicom_reported_window_start_min'],
                   window_end_min='' if scan['dicom_reported_window_end_min'] is None else scan['dicom_reported_window_end_min'],
                   nominal_window_start_min='' if scan.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing') else nominal_window(scan.get('tracer','FBP'))[0],nominal_window_end_min='' if scan.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing') else nominal_window(scan.get('tracer','FBP'))[1],timing_source=scan['timing_warning'],
                   metadata_group=scan['metadata'].get('Group',''),sex=scan['metadata'].get('Sex',''),age=scan['metadata'].get('Age',''),
                   source_description=scan['metadata']['Description'])
        rows.append(row)
    manifest=output/'manifest.csv'
    with manifest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return manifest
