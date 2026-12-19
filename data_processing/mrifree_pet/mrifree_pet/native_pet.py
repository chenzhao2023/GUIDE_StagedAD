"""Read supported native PET without editing the acquisition or source metadata."""
from pathlib import Path
import json
import nibabel as nib
import numpy as np
from .images import PipelineError,volume


def convert_ecat_frame(path,index,output,*,storage_convention_fallback=False):
    import nibabel.ecat as ec
    im=ec.load(str(path));data=im.get_frame(index,orientation='neurological' if storage_convention_fallback else None);affine=im.get_frame_affine(index)
    if data.ndim!=3 or not np.isfinite(data).all():raise PipelineError('Invalid ECAT voxel array')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);dest=output/'ecat_frame.nii.gz'
    nib.save(volume(data,affine),dest)
    # Check conversion has not changed calibration or voxel/world coordinates.
    check=nib.load(dest)
    if not np.allclose(check.get_fdata(),data,rtol=1e-6,atol=1e-8) or not np.allclose(check.affine,affine,atol=1e-4):
        raise PipelineError('ECAT conversion verification failed')
    (output/'conversion.json').write_text(json.dumps({'source':str(path),'frame_index':index,'reader':'nibabel.ecat','orientation':'ECAT published LPI fallback; scan pose unverified' if storage_convention_fallback else 'NiBabel patient-orientation handling + per-frame affine','source_orientation_code':int(im.header['patient_orientation']),'calibration':'ECAT main calibration multiplied by subheader scale; no additional decay correction'},indent=2))
    return dest


def stack_verified_dicom(paths,output,reason=''):
    """Fallback for complete single-frame PET, independent of StudyTime grouping.

    Decode every slice with its own rescale parameters; construct affine from
    DICOM LPS geometry, then transform world coordinates to NIfTI RAS.
    """
    import pydicom
    ds=[pydicom.dcmread(p) for p in paths]
    if not ds:raise PipelineError('Empty DICOM frame')
    d=ds[0];iop=np.array(d.ImageOrientationPatient,float)
    x,y=iop[:3],iop[3:];normal=np.cross(x,y)
    if not np.allclose([np.linalg.norm(x),np.linalg.norm(y),np.dot(x,y)],[1,1,0],atol=1e-4):
        raise PipelineError('Invalid DICOM direction cosines')
    ds.sort(key=lambda d:float(np.dot(np.array(d.ImagePositionPatient,float),normal)))
    positions=np.array([np.array(d.ImagePositionPatient,float) for d in ds]);gaps=np.diff(positions,axis=0)
    if len(ds)<2 or not np.allclose(gaps,gaps[0],atol=.01,rtol=0) or np.linalg.norm(gaps[0])<.01:
        raise PipelineError('Incomplete/irregular DICOM grid; conversion fallback refused')
    series={str(d.get('SeriesInstanceUID','')) for d in ds}
    if len(series)!=1:raise PipelineError('Fallback cannot merge reconstruction series')
    for d in ds:
        if not np.allclose(np.array(d.ImageOrientationPatient,float),iop,atol=1e-6) or not np.allclose(d.PixelSpacing,ds[0].PixelSpacing,atol=1e-6):
            raise PipelineError('Fallback frame geometry mismatch')
    planes=[]
    for d in ds:
        arr=d.pixel_array
        if arr.ndim!=2 or arr.shape!=(int(ds[0].Rows),int(ds[0].Columns)):raise PipelineError('DICOM pixel shape mismatch')
        slope=float(d.get('RescaleSlope',1));intercept=float(d.get('RescaleIntercept',0))
        if not np.isfinite([slope,intercept]).all() or slope<=0:raise PipelineError('Invalid DICOM intensity scale')
        planes.append(arr.astype(np.float64)*slope+intercept)
    data=np.stack(planes,axis=2)
    if not np.isfinite(data).all():raise PipelineError('Non-finite decoded PET voxels')
    affine=np.eye(4);affine[:3,0]=y*float(ds[0].PixelSpacing[0]);affine[:3,1]=x*float(ds[0].PixelSpacing[1]);affine[:3,2]=gaps[0];affine[:3,3]=positions[0]
    affine=np.diag([-1,-1,1,1])@affine
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    nib.save(volume(data,affine),output)
    output.with_suffix('.conversion.json').write_text(json.dumps({'reader':'pydicom audited geometric slice stack','fallback_reason':reason,'slice_count':len(ds),'scaling':'per-slice RescaleSlope and RescaleIntercept','geometry':'ImageOrientationPatient, PixelSpacing, full ImagePositionPatient step; LPS to RAS'},indent=2))
    return output


def count_frames_to_rate(images,durations,output):
    """After DICOM rescaling, CNTS / recorded seconds -> CPS for unequal exposures.

    This is exposure normalization, not an invented counts-to-Bq calibration.
    Subsequent duration-weighted averaging sums corrected counts / exposure.
    """
    if len(images)!=len(durations) or not durations or not np.isfinite(durations).all() or min(durations)<=0:
        raise PipelineError('CNTS rate normalization requires a known positive duration per frame')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);converted=[]
    for index,(path,duration) in enumerate(zip(images,durations)):
        image=nib.load(path);data=image.get_fdata()
        if not np.isfinite(data).all():raise PipelineError('Non-finite count data')
        dest=output/f'frame_{index}_cps.nii.gz'
        nib.save(volume(data/float(duration),image.affine),dest);converted.append(dest)
    (output/'normalization.json').write_text(json.dumps({'source_units':'CNTS','prepared_units':'CPS','durations_seconds':list(durations),'formula':'rescaled_voxel_counts / ActualFrameDuration_seconds','Bq_calibration_applied':False},indent=2))
    return converted
