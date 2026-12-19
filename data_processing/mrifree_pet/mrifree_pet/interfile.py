"""Narrow research reader for documented HRRT float Interfile reconstructions.

No inferred activity calibration or applied corrections. Original floats retained.
HRRT storage axes LPI follow Neu et al. 2012 (doi:10.3389/fninf.2012.00008).
"""
from datetime import datetime
from pathlib import Path
import re,json
import numpy as np
import nibabel as nib
from .images import PipelineError,volume

PROFILE='HRRT/inki-2006-may-OSEM3D-OP/float32/LPI'
SOURCE='https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2012.00008/full'


def read_header(path):
    text=Path(path).read_text(encoding='utf-8-sig',errors='strict')
    if not text.lstrip().upper().startswith('!INTERFILE'):raise PipelineError('Not an Interfile text header')
    result={}
    for line in text.splitlines():
        if ':=' not in line:continue
        key,value=line.split(':=',1);key=key.strip().lstrip('!').lower();value=value.strip()
        if key in result and result[key]!=value:raise PipelineError(f'Conflicting Interfile header key: {key}')
        result[key]=value
    return result


def determine_dtype(data,header):
    explicit=header.get('imagedata byte order',header.get('image data byte order',header.get('byte order',''))).lower().replace('-','').replace(' ','')
    if explicit:
        if explicit not in ('littleendian','bigendian'):raise PipelineError('Unsupported declared Interfile byte order')
        return '<f4' if explicit=='littleendian' else '>f4','explicit_header'
    # Examine evenly distributed chunks, rather than judging the skull/background.
    # A rejected endian produces NaN/Inf in this finite nonnegative OSEM image.
    total=data.stat().st_size;payload=bytearray()
    length=min(65536,total)//4*4
    with data.open('rb') as f:
        for fraction in (0,.2,.4,.6,.8,1):
            offset=int((total-length)*fraction)//4*4;f.seek(offset);payload.extend(f.read(length))
    accepted=[]
    evidence={}
    for dtype in ('<f4','>f4'):
        sample=np.frombuffer(payload,dtype=dtype)
        evidence[dtype]={'nonfinite':int((~np.isfinite(sample)).sum()),'negative':int((sample<0).sum())}
        if np.isfinite(sample).all() and np.all(sample>=0):accepted.append(dtype)
    if len(accepted)!=1:raise PipelineError('Interfile endian remains ambiguous; explicit source byte-order evidence required')
    return accepted[0],{'basis':'unique finite nonnegative IEEE float interpretation for the identified OSEM profile','sample_evidence':evidence}


def audit_interfile(item,paths):
    if not item.get('allow_unverified_native_inputs'):
        raise PipelineError('HRRT Interfile research reader requires --allow-unverified-native-inputs; absolute calibration/applied-correction flags remain unverified')
    if item.get('frame_policy') not in ('available-frames-no-timing','four-frame-no-timing'):
        raise PipelineError('HRRT research reader requires an explicit timing-unchecked frame policy')
    headers=sorted(p for p in paths if p.name.lower().endswith('.i.hdr'))
    if not headers or len(paths)!=2*len(headers):raise PipelineError('Interfile folder must contain matched .i and .i.hdr pairs only')
    frames=[];shape0=zooms0=None;units=set();seen=set()
    for path in headers:
        data=Path(str(path)[:-4]);h=read_header(path)
        if not data.is_file():raise PipelineError(f'Missing Interfile binary for {path.name}')
        if h.get('originating system')!='HRRT' or h.get('reconstruction method')!='inki-2006-may-OSEM3D-OP':
            raise PipelineError('Interfile reconstruction is outside the supported documented HRRT profile')
        if h.get('data format')!='image' or h.get('number format')!='float' or h.get('number of bytes per pixel')!='4' or h.get('number of dimensions')!='3':
            raise PipelineError('HRRT adapter supports 3D reconstructed IEEE float32 only')
        if h.get('patient id')!=item['subject_id']:raise PipelineError('CSV/Interfile subject mismatch')
        if datetime.strptime(h['study date (dd:mm:yryr)'],'%d:%m:%Y').date().isoformat()!=item['scan_date']:
            raise PipelineError('CSV/Interfile study-date mismatch')
        if not re.search(r'_'+re.escape(item['image_id'])+r'\.i$',data.name):raise PipelineError('Folder/Interfile image ID mismatch')
        # ADNI appends Series/Image IDs after the original data filename recorded in the header.
        declared=Path(h.get('name of data file','')).name
        original_name=re.sub(r'_S\d+_I\d+(?=\.i$)','',data.name)
        if declared!=original_name and declared!=data.name:raise PipelineError('Interfile header/binary filename mismatch')
        shape=tuple(int(h[f'matrix size [{n}]']) for n in (1,2,3))
        zooms=tuple(float(h[f'scaling factor (mm/pixel) [{n}]']) for n in (1,2,3))
        if min(shape)<2 or not np.isfinite(zooms).all() or min(zooms)<=0 or data.stat().st_size!=int(np.prod(shape))*4:
            raise PipelineError('HRRT binary length/dimensions/voxel-spacing mismatch')
        if shape0 is not None and (shape!=shape0 or not np.allclose(zooms,zooms0,atol=1e-6,rtol=0)):
            raise PipelineError('Inconsistent Interfile spatial frame grids')
        shape0,zooms0=shape,zooms
        if any(not h.get(k) for k in ('norm file used','atten file used','scatter file used')):
            raise PipelineError('HRRT reconstruction lacks normalization/attenuation/scatter input records')
        number=int(h['frame'])
        if number in seen:raise PipelineError('Duplicate Interfile frame number')
        seen.add(number);dtype,evidence=determine_dtype(data,h)
        duration=float(h.get('image duration','0'))
        frames.append({'frame_number':number,'duration_seconds':duration if duration>0 else None,
            'relative_start_seconds':float(h.get('image relative start time','0')),
            'interfile_data':str(data),'interfile_header':str(path),'dtype':dtype,'dtype_evidence':evidence,
            'shape':list(shape),'zooms_mm':list(zooms),'files':[str(data),str(path)],
            'source_header':h})
        units.add(h.get('calibration unit',''))
    if len(units)!=1:raise PipelineError('Mixed Interfile calibration-unit declarations')
    frames.sort(key=lambda f:f['frame_number'])
    if [f['frame_number'] for f in frames]!=list(range(len(frames))):
        raise PipelineError('Missing/interrupted HRRT frame sequence')
    if item.get('frame_policy')=='four-frame-no-timing' and len(frames)!=4:
        raise PipelineError(f'Four-frame policy requires exactly 4 complete frames; found {len(frames)}')
    unit=next(iter(units))
    return {**item,'input_format':'HRRT_INTERFILE','frames':frames,'source_files':[str(p) for p in paths],
        'file_count':len(paths),'frame_count':len(frames),'series_uid':'','source_units':unit or 'HRRT_NATIVE_RELATIVE',
        'prepared_units':unit or 'HRRT_NATIVE_RELATIVE','resolution_status':'native_unharmonized','resolution_mm':'unknown',
        'dicom_reported_window_start_min':None,'dicom_reported_window_end_min':None,
        'timing_verification':'not_evaluated_available_frames' if item['frame_policy']=='available-frames-no-timing' else 'not_evaluated_four_frame',
        'timing_warning':'HRRT native research input; timing and phase not evaluated; absolute calibration/applied corrections unverified',
        'native_input_status':'native_reconstruction_unverified_research','orientation_status':'published_HRRT_LPI_storage_convention; scan_pose_unverified',
        'intensity_status':'native_float_values_preserved; absolute_calibration_and_applied_corrections_unverified',
        'input_warnings':['HRRT reconstruction input files are declared; actual applied correction/calibration flags are not verified','Published HRRT LPI coordinate convention; visual orientation QC required'],
        'native_format_profile':PROFILE,'native_format_source':SOURCE}


def convert_interfile_frame(frame,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    data=np.fromfile(frame['interfile_data'],dtype=frame['dtype']).reshape(tuple(frame['shape']),order='F')
    if not np.isfinite(data).all() or np.any(data<0):raise PipelineError('HRRT OSEM payload is not finite/nonnegative under selected endian')
    zooms=np.array(frame['zooms_mm'],float);shape=np.array(frame['shape'],float)
    # X right->left, Y anterior->posterior, Z superior->inferior: LPI in RAS world.
    affine=np.diag([*list(-zooms),1.]);affine[:3,3]=(shape-1)*zooms/2
    dest=output/'hrrt_native_frame.nii.gz';nib.save(volume(data,affine),dest)
    check=nib.load(dest)
    if not np.array_equal(check.get_fdata(),data) or not np.allclose(check.affine,affine,atol=1e-5):
        raise PipelineError('HRRT conversion round-trip value/affine verification failed')
    (output/'conversion.json').write_text(json.dumps({'source_data':frame['interfile_data'],'source_header':frame['interfile_header'],'profile':PROFILE,'source':SOURCE,'dtype':frame['dtype'],'dtype_evidence':frame['dtype_evidence'],'voxel_order':'x-fastest / Fortran reshape','axis_codes':'LPI','intensity_operation':'none; original float values retained','absolute_calibration':'unverified','origin':'volume center; anatomical translation estimated during registration'},indent=2))
    return dest
