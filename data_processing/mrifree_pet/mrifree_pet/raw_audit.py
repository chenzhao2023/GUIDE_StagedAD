"""Conservative raw PET adapters. Never alter original files or infer missing anatomy."""
from collections import defaultdict
from datetime import datetime,timedelta,timezone
from pathlib import Path
import re,warnings
import numpy as np
from .images import PipelineError


def acquisition_check(frames):
    durations=[f['duration_seconds'] for f in frames]
    if not durations or not np.isfinite(durations).all() or min(durations)<=0:
        raise PipelineError('Missing/nonpositive PET frame duration')
    for a,b in zip(frames,frames[1:]):
        gap=b['relative_start_seconds']-a['relative_start_seconds']-a['duration_seconds']
        if gap < -2 or gap > 10:
            raise PipelineError(f'Incomplete/overlapping PET acquisition: frame gap {gap:.3f} seconds')
    span=frames[-1]['relative_start_seconds']+durations[-1]-frames[0]['relative_start_seconds']
    if abs(sum(durations)-1200)>6 or abs(span-1200)>10:
        raise PipelineError(f'Incomplete/nonstandard late-phase acquisition: {len(frames)} frames, {sum(durations):.3f} seconds; require approximately 1200 seconds')


def audit_dicom(item,paths):
    import pydicom
    from .inputs import scan_date,dicom_datetime
    no_timing=item.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing')
    datasets=[];seen=set()
    for path in paths:
        try:d=pydicom.dcmread(path,stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError as exc:
            raise PipelineError(f'Unsupported non-DICOM input: {path}') from exc
        if str(d.get('PatientID','')).strip()!=item['subject_id'] or d.get('Modality')!='PT':
            raise PipelineError(f'CSV/DICOM subject or modality mismatch: {path}')
        if scan_date(str(d.get('AcquisitionDate',d.get('StudyDate','')))).isoformat()!=item['scan_date']:
            raise PipelineError(f'CSV/DICOM date mismatch: {path}')
        embedded=re.search(r'_(I\d+)(?:\.dcm)?$',path.name,re.I)
        if embedded and embedded.group(1).upper()!=item['image_id']:
            raise PipelineError(f'Folder/file image ID mismatch: {path}')
        uid=str(d.get('SOPInstanceUID',''))
        if not uid or uid in seen:raise PipelineError(f'Missing/duplicate DICOM SOPInstanceUID: {path}')
        seen.add(uid)
        if not {'ATTN','SCAT','DECY'}.issubset(set(d.get('CorrectedImage',[]))):
            raise PipelineError(f'Raw PET requires documented attenuation/scatter/decay correction: {path}')
        if int(d.get('NumberOfFrames',1))!=1:raise PipelineError('Enhanced multiframe DICOM requires a separate input adapter')
        required=('ImagePositionPatient','ImageOrientationPatient','PixelSpacing') if no_timing else ('FrameReferenceTime','ActualFrameDuration','ImagePositionPatient','ImageOrientationPatient','PixelSpacing','AcquisitionTime')
        for key in required:
            if key not in d:raise PipelineError(f'Missing raw frame/geometry field {key}: {path}')
        datasets.append(d)
    for key in ('StudyInstanceUID','FrameOfReferenceUID','Units','DecayCorrection','Rows','Columns','ImageOrientationPatient','PixelSpacing'):
        if len({str(d.get(key,'')) for d in datasets})!=1:raise PipelineError(f'Mixed raw PET {key}: {item["image_id"]}')
    first=datasets[0];units=str(first.get('Units',''))
    decay=str(first.get('DecayCorrection',''))
    metadata_warnings=[]
    if decay not in ('START','ADMIN'):
        if not (no_timing and item.get('allow_unverified_metadata')):
            raise PipelineError('Unsupported raw PET decay-reference convention')
        metadata_warnings.append(f'DICOM DecayCorrection={decay!r} conflicts with CorrectedImage DECY; source intensities retained, decay convention unverified; no extra decay correction applied')
    if units not in ('CNTS','BQML'):raise PipelineError('Unsupported raw PET intensity units')
    # FrameReferenceTime is a representative time, NOT necessarily the frame start.
    # Cluster only sub-second within-frame header jitter, preserving original values.
    by_ref=defaultdict(list);centers=[]
    for index in sorted(range(len(paths)),key=lambda i:float(datasets[i].get('FrameReferenceTime',float(datasets[i].get('TemporalPositionIdentifier',0))*1000))):
        ref=float(datasets[index].get('FrameReferenceTime',float(datasets[index].get('TemporalPositionIdentifier',0))*1000))
        if not np.isfinite(ref):raise PipelineError('Non-finite PET frame reference time')
        if not centers or ref-centers[-1]>100:centers.append(ref)
        by_ref[centers[-1]].append(index)
    by_clock=defaultdict(list)
    for i,d in enumerate(datasets):
        by_clock[dicom_datetime(d.get('AcquisitionDate',d.get('StudyDate','')),d.get('AcquisitionTime','000000'))].append(i)
    candidates=[('frame_reference',list(by_ref.values()))]
    if len(by_clock)>1:candidates.append(('acquisition_clock',list(v for k,v in sorted(by_clock.items()))))
    errors=[];plans=[]
    for grouping,groups in candidates:
        try:
            # Some exports put the entire series slice count in NumberOfSlices.
            # Accept that interpretation only when every file and declared time
            # slice is accounted for by equally sized independently timed groups.
            series_slice_total=(no_timing and item.get('allow_unverified_metadata') and len(groups)>1
                and len({len(g) for g in groups})==1
                and all(int(d.get('NumberOfSlices',0))==len(paths)
                        and int(d.get('NumberOfTimeSlices',0))==len(groups) for d in datasets))
            descriptions=[];positions0=None;clock_starts=[];refs=[];excluded=[]
            for indices in groups:
                try:
                    ds=[datasets[i] for i in indices]
                    durations=np.array([float(d.get('ActualFrameDuration',0))/1000 for d in ds])
                    if not no_timing and (not np.isfinite(durations).all() or np.ptp(durations)>.1 or min(durations)<=0):
                        raise PipelineError('Inconsistent PET frame durations within volume')
                    duration=float(np.median(durations)) if np.isfinite(durations).all() and min(durations)>0 and np.ptp(durations)<=.1 else None
                    positions=[tuple(round(float(v),4) for v in d.ImagePositionPatient) for d in ds]
                    if len(set(positions))!=len(ds):
                        raise PipelineError('Duplicate slice positions inside frame')
                    ordered_positions=np.array(sorted(positions),dtype=float)
                    if not series_slice_total and any(int(d.get('NumberOfSlices',len(ds)))!=len(ds) for d in ds):
                        raise PipelineError('Incomplete PET frame: slice count disagrees with DICOM declaration')
                    # Verify a regular 3D grid before conversion; never fill absent slices.
                    orient=np.array(ds[0].ImageOrientationPatient,float);normal=np.cross(orient[:3],orient[3:])
                    projections=sorted(np.dot(np.array(p),normal) for p in positions)
                    if len(projections)<2 or not np.allclose(np.diff(projections),np.median(np.diff(projections)),atol=.01,rtol=0):
                        raise PipelineError('Missing/irregular PET spatial slices')
                    if positions0 is not None and (ordered_positions.shape!=positions0.shape or not np.allclose(ordered_positions,positions0,atol=.01,rtol=0)):
                        raise PipelineError('Inconsistent spatial grids between complete frames')
                    if positions0 is None:positions0=ordered_positions
                    starts={dicom_datetime(d.get('AcquisitionDate',d.get('StudyDate','')),d.get('AcquisitionTime','000000')) for d in ds}
                    if len(starts)!=1 and not no_timing:raise PipelineError('Inconsistent frame acquisition start times')
                    clock_starts.append(min(starts));refs.append(float(np.median([float(d.get('FrameReferenceTime',float(d.get('TemporalPositionIdentifier',0))*1000)) for d in ds])))
                    descriptions.append({'frame_reference_ms':refs[-1],'duration_seconds':duration,
                        'original_duration_range_seconds':[float(min(durations)),float(max(durations))],
                        'recorded_acquisition_start':clock_starts[-1].isoformat(),'files':[str(paths[i]) for i in indices]})
                except PipelineError as exc:
                    spatial_error=str(exc).startswith(('Duplicate slice positions inside frame','Incomplete PET frame:','Missing/irregular PET spatial slices'))
                    if item.get('frame_policy')=='available-frames-no-timing' and spatial_error:
                        excluded.append({'reason':str(exc),'files':[str(paths[i]) for i in indices]})
                        continue
                    raise
            if not descriptions:raise PipelineError('No complete spatial frame remains')
            common_clock=len(set(clock_starts))==1 and len(groups)>1
            for f,clock,ref in zip(descriptions,clock_starts,refs):
                relative=(ref-refs[0])/1000 if common_clock else (clock-clock_starts[0]).total_seconds()
                f['relative_start_seconds']=relative
                f['start']=(clock_starts[0]+timedelta(seconds=relative)).isoformat()
            if no_timing:
                if item.get('frame_policy')=='four-frame-no-timing' and len(descriptions)!=4:raise PipelineError(f'Four-frame policy requires exactly 4 complete frames; found {len(descriptions)}')
            else:acquisition_check(descriptions)
            plans.append({'score':sum(len(f['files']) for f in descriptions),'grouping':grouping,'descriptions':descriptions,'common_clock':common_clock,'excluded':excluded,'series_slice_total':series_slice_total})
        except PipelineError as exc:errors.append(f'{grouping}: {exc}')
    if not plans:raise PipelineError('No unambiguous complete frame grouping: '+'; '.join(errors))
    best=max(plans,key=lambda x:x['score'])
    if best['series_slice_total']:
        metadata_warnings.append('NumberOfSlices interpreted as series total; all declared time slices accounted for by equally sized complete regular spatial grids')
    grouping=best['grouping'];descriptions=best['descriptions'];common_clock=best['common_clock'];excluded=best['excluded']
    series=sorted({str(d.get('SeriesInstanceUID','')) for d in datasets})
    if '' in series:raise PipelineError('Missing PET SeriesInstanceUID')
    if len(series)>1:
        if not first.get('StudyInstanceUID') or not first.get('FrameOfReferenceUID'):
            raise PipelineError('Separate PET series require explicit common study and frame-of-reference identity')
        # A frame can be a separate series, but alternative reconstructions cannot mix.
        per_frame=[{str(datasets[paths.index(Path(p))].SeriesInstanceUID) for p in f['files']} for f in descriptions]
        if any(len(s)!=1 for s in per_frame):raise PipelineError('Mixed reconstruction series inside one PET frame')
    warnings_out=[]
    if excluded:warnings_out.append(f'{len(excluded)} incomplete/ambiguous frame groups excluded; only complete spatial volumes retained; see provenance')
    declared=sorted({int(d.get('NumberOfTimeSlices',len(descriptions))) for d in datasets})
    if declared!=[len(descriptions)]:warnings_out.append('NumberOfTimeSlices disagrees with complete independently reconstructed volumes')
    if not no_timing and any(abs(b['relative_start_seconds']-a['relative_start_seconds']-a['duration_seconds'])>2 for a,b in zip(descriptions,descriptions[1:])):
        warnings_out.append('Minor inter-frame acquisition gap (up to 10 seconds) retained; no missing-time interpolation')
    if no_timing:warnings_out.append('Explicit frame policy '+item['frame_policy']+': early/late phase, uptake window and contiguity not evaluated')
    if common_clock and not no_timing:warnings_out.append('Shared AcquisitionTime; relative spacing from FrameReferenceTime; absolute uptake window remains protocol_assumed')
    if len(series)>1:warnings_out.append('Frames stored in separate series; same study, reference geometry, units, decay convention and acquisition coverage verified')
    reported_start=reported_end=None
    seq=first.get('RadiopharmaceuticalInformationSequence',[])
    if not no_timing and not common_clock and len(seq)==1 and seq[0].get('RadiopharmaceuticalStartTime'):
        injection=dicom_datetime(first.get('AcquisitionDate',first.get('StudyDate','')),seq[0].RadiopharmaceuticalStartTime)
        start=datetime.fromisoformat(descriptions[0]['start'])
        if injection>start:injection-=timedelta(days=1)
        end=datetime.fromisoformat(descriptions[-1]['start'])+timedelta(seconds=descriptions[-1]['duration_seconds'])
        reported_start=(start-injection).total_seconds()/60;reported_end=(end-injection).total_seconds()/60
    normalize_counts=(units=='CNTS' and all(f['duration_seconds'] for f in descriptions) and np.ptp([f['duration_seconds'] for f in descriptions])>.1)
    return {**item,'metadata_warnings':metadata_warnings,'requires_count_rate_normalization':bool(normalize_counts),'prepared_units':'CPS' if normalize_counts else units,'input_format':'DICOM','frames':descriptions,'file_count':len(paths),'retained_file_count':sum(len(f['files']) for f in descriptions),'source_files':[str(p) for p in paths],'excluded_frames':excluded,'dropped_frame_count':len(excluded),'frame_count':len(descriptions),
        'source_units':units,'series_uid':'|'.join(series),'frame_grouping':grouping,'input_warnings':warnings_out,
        'dicom_reported_window_start_min':reported_start,'dicom_reported_window_end_min':reported_end,
        'timing_verification':('not_evaluated_available_frames' if item.get('frame_policy')=='available-frames-no-timing' else 'not_evaluated_four_frame') if no_timing else ('dicom_reported_unvalidated' if reported_start is not None else 'protocol_assumed'),
        'timing_warning':'; '.join(warnings_out+['Injection/acquisition clocks unvalidated; no forced nominal-window relabelling']),
        'resolution_status':'native_unharmonized','resolution_mm':'unknown','acquisition_duration_seconds':sum(f['duration_seconds'] or 0 for f in descriptions)}


def audit_ecat(item,paths):
    import nibabel.ecat as ec
    no_timing=item.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing')
    if len(paths)!=1:raise PipelineError('ECAT adapter requires exactly one unambiguous volume file')
    path=paths[0];im=ec.load(str(path));h=im.header;sub=im.get_subheaders().subheaders
    def text(key):return bytes(h[key]).decode('ascii',errors='strict').rstrip('\x00 ').strip()
    if text('patient_id')!=item['subject_id']:raise PipelineError('CSV/ECAT subject mismatch')
    if item['image_id'] not in path.stem:raise PipelineError('Folder/file ECAT image ID mismatch')
    date=datetime.fromtimestamp(int(h['scan_start_time']),timezone.utc).date().isoformat()
    if date!=item['scan_date']:raise PipelineError(f'CSV/ECAT UTC date mismatch ({date}); explicit timezone review required')
    if int(h['file_type'])!=7 or int(h['num_gates'])!=1 or int(h['num_bed_pos'])!=0:
        raise PipelineError('Only ungated single-bed ECAT7 PET volumes are supported')
    orientation=int(h['patient_orientation'])
    fallback=orientation==8 and bool(item.get('allow_unverified_native_inputs')) and no_timing
    if orientation!=3 and not fallback:
        raise PipelineError(f'ECAT orientation requires review: code {orientation}; only documented head-first supine is supported')
    if int(h['num_frames'])!=len(sub) or len(im.shape)!=4 or im.shape[3]!=len(sub):raise PipelineError('Incomplete ECAT frame directory')
    if not np.isfinite(float(h['ecat_calibration_factor'])) or float(h['ecat_calibration_factor'])<=0:raise PipelineError('Invalid ECAT calibration factor')
    units=text('data_units').lower().replace(' ','')
    if units not in ('bq/cc','bq/ml','bqml','nci/cc','uci/cc'):raise PipelineError(f'Unsupported/unknown ECAT uptake units: {units}')
    frames=[]
    for n,d in enumerate(sub):
        flags=int(d['corrections_applied'])
        # ECAT ProcessingCode: measured/calculated attenuation, 2D/3D scatter, decay.
        if not (flags & (2|4) and flags & (64|128) and flags & 512):raise PipelineError('ECAT lacks documented attenuation/scatter/decay correction')
        if float(d['decay_corr_fctr'])<=0 or not np.isfinite(float(d['scale_factor'])) or float(d['scale_factor'])<=0:
            raise PipelineError('Invalid ECAT intensity/decay scaling')
        affine=im.get_frame_affine(n)
        if not np.isfinite(affine).all() or (n and (im.get_subheaders().get_shape(n)!=im.get_subheaders().get_shape(0) or not np.allclose(affine,im.get_frame_affine(0),atol=1e-4))):
            raise PipelineError('Inconsistent ECAT frame geometry')
        frames.append({'ecat_index':n,'relative_start_seconds':float(d['frame_start_time'])/1000,'duration_seconds':float(d['frame_duration'])/1000,'files':[str(path)],'corrections_applied':flags,'decay_correction_factor':float(d['decay_corr_fctr'])})
    if not no_timing and [f['relative_start_seconds'] for f in frames]!=sorted(f['relative_start_seconds'] for f in frames):raise PipelineError('Unordered ECAT frames')
    if no_timing:
        if item.get('frame_policy')=='four-frame-no-timing' and len(frames)!=4:raise PipelineError(f'Four-frame policy requires exactly 4 complete frames; found {len(frames)}')
    else:acquisition_check(frames)
    # Never synthesize absolute uptake timing from epoch fields with unknown timezone conventions.
    return {**item,'native_input_status':'unverified_orientation_research' if fallback else 'audited_native','orientation_status':'ECAT_LPI_fallback_orientation_unverified' if fallback else 'ECAT_header_HFS','original_ecat_orientation_code':orientation,'intensity_status':'ECAT_calibrated_voxel_reader','input_format':'ECAT7','frames':frames,'file_count':1,'frame_count':len(frames),
        'source_units':text('data_units'),'series_uid':'','dicom_reported_window_start_min':None,'dicom_reported_window_end_min':None,
        'timing_verification':('not_evaluated_available_frames' if item.get('frame_policy')=='available-frames-no-timing' else 'not_evaluated_four_frame') if no_timing else 'protocol_assumed','timing_warning':('Unchecked frame policy: uptake window, phase and frame spacing not evaluated' if no_timing else 'ECAT frame offsets/durations verified; absolute injection window not independently validated'),
        'resolution_status':'native_unharmonized','resolution_mm':'unknown','acquisition_duration_seconds':sum(f['duration_seconds'] for f in frames),
        'input_warnings':['ECAT converted with NiBabel frame affine and calibrated data; inspect orientation during visual QC']}


def audit_raw(item):
    paths=sorted(p for p in Path(item['dicom_dir']).rglob('*') if p.is_file())
    if not paths:raise PipelineError(f'Empty PET folder: {item["image_id"]}')
    extensions={p.suffix.lower() for p in paths}
    if extensions=={'.v'}:return audit_ecat(item,paths)
    if '.i' in extensions or '.hdr' in extensions:
        if item.get('allow_unverified_native_inputs'):
            from .interfile import audit_interfile
            return audit_interfile(item,paths)
        raise PipelineError('Interfile requires reviewed conversion: byte order, anatomical orientation and quantitative scaling are not fully declared; no guessed affine or endian conversion')
    return audit_dicom(item,paths)
