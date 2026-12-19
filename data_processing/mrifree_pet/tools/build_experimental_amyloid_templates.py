"""Rebuild local experimental candidates from preserved MNI AD/YC averages.

These are unvalidated registration candidates. Source license CC BY-NC-ND;
local non-commercial adaptation only, not redistribution of derived assets.
"""
import argparse
from pathlib import Path
import hashlib
import numpy as np
import nibabel as nib


def build(sources,output):
    output.mkdir(parents=True,exist_ok=True)
    for tracer,tag in [('NAV4694','NAV')]:
        ad=nib.load(sources/f'ADavg_{tag}_2_MNI.nii.gz')
        yc=nib.load(sources/f'YCavg_{tag}_2_MNI.nii.gz')
        if ad.shape!=yc.shape or not np.allclose(ad.affine,yc.affine,atol=1e-6):
            raise ValueError('Group-average grids differ')
        x,y=ad.get_fdata(),yc.get_fdata()
        if not np.isfinite(x).all() or not np.isfinite(y).all() or min(x.min(),y.min())<0:
            raise ValueError('Invalid image values')
        im=nib.Nifti1Image(((x+y)*.5).astype(np.float32),ad.affine)
        im.set_qform(ad.affine,code=2);im.set_sform(ad.affine,code=2);im.header.set_xyzt_units('mm')
        p=output/f'Template_{tracer}_AD_YC_balanced_research.nii.gz'
        if p.exists():raise ValueError(f'Refusing to overwrite {p}')
        nib.save(im,p);print(tracer,hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.sources,args.output)
