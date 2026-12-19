# 1. Pre:
## 1.1 Download:
https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall

## 1.2 Install freesurfer on macos
https://surfer.nmr.mgh.harvard.edu/fswiki//FS7_mac

## 1.3 Install freesurfer on Linux
Linux

Ubuntu 22 amd64 (64b) DEB installer *

7.4.1 release

June 2023

freesurfer_ubuntu22-7.4.1_amd64.deb

6.6G

MD5: bfe85dd76677cfb7ca2b247b9ac6148e

wget https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/freesurfer_ubuntu22-7.4.1_amd64.deb

`sudo dpkg -i freesurfer_ubuntu_xxx.deb`

## 1.4 configuration
https://surfer.nmr.mgh.harvard.edu/fswiki//FS7_linux

`export FREESURFER_HOME=/usr/local/freesurfer/8.0.0-beta [or other version]`
`export FREESURFER_HOME=/usr/local/freesurfer/7.4.1`
`source $FREESURFER_HOME/SetUpFreeSurfer.sh`

copy the license to the $FREESURFER_HOME, input the following license to `license.txt`

```
<the contents of your own FreeSurfer license.txt (free from https://surfer.nmr.mgh.harvard.edu/registration.html)>
```


# 2. MRI image processing
Command line usage:
recon-all –s [subject_name] -i [image_path] -all
-s [subject_name]: the name of the patient, is defined by user
-i [image_path]: the path to the nii file
-all recon-all to process all images

Example:  `recon-all -s I<image_id> -i /mnt/d/AD/ADNI/processed_image/MRI/<subject_id>/I<image_id>.nii -all`
Example2: `recon-all -s I<image_id> -i /mnt/d/AD/AIBL/image2/MRI/2/I<image_id>.nii -all`

# 3. PET image processing tutorial
https://surfer.nmr.mgh.harvard.edu/fswiki/PetSurfer

Example:
Find the corresponding MRI and PEI images for registration


## 3.1 Create a segmentation for the GTM (this is an extension of the FS recon-all analysis)

Example: `gtmseg --s I<image_id>`
Example2: `gtmseg --s I<image_id>`

where "subject" is the name of the FreeSurfer subject when you ran recon-all. This creates a high-resolution segmentation (gtmseg.mgz) in the FS folder used to run the PVC methods. This should take about an hour or two. gtmseg.mgz will use aseg.mgz for subcortical structures, ?h.aparc.annot for cortical structures, and will estimate some extra-cerebral structures. There are ways to customize this segmentation to use different ROI definitions (eg, aparc.a2009s instead of aparc). This will create a file called $SUBJECTS_DIR/subject/mri/gtmseg.mgz


**This will take about an hour. When it finishes, you will see a new image called gtmseg.mgz located in the folder `I<image_id>/mri`. You can view this in freeview by typing**

Change $SUBJECT_DIR to new path
`export SUBJECTS_DIR=/path/to/data/adni12go/freesurfer`

`export SUBJECTS_DIR=/media/z/data/adni12go`

## 3.2 Registering the PET data to the anatomical image (MRI)

You have three options for coregistering your data: 
- If you have only one PET image, then you just use that as your template. 
- If you have multiple PET images, on the other hand, you can either average all of the PET images together to create a template, or extract a single image.

Example: 
`mri_convert /mnt/d/AD/ADNI/processed_image/PET/<subject_id>/I<image_id>.nii --frame 0 /mnt/d/AD/ADNI/processed_image/PET/<subject_id>/I<image_id>/template.nii.gz`

Go to $SUBJECT_DIR/I<image_id>
`mri_convert /mnt/d/AD/ADNI/processed_image/PET/<subject_id>/I239487_conv.nii --frame 0 template.nii.gz`

Example2:
Go to $SUBJECT_DIR/I<image_id>
`mri_convert /mnt/d/AD/AIBL/image2/PET/2/I<image_id>.nii --frame 0 template.nii.gz`

Then, use this for the **coregistration**:

Example: `mri_coreg --s I<image_id> --mov template.nii.gz --reg template.reg.lta`
Example2: `mri_coreg --s I<image_id> --mov template.nii.gz --reg template.reg.lta`

Visualize the registration

`tkregisterfv --mov template.nii.gz --reg template.reg.lta --surfs`

or

`tkregisterfv --mov template.nii.gz --targ /usr/local/freesurfer/7.4.1/subjects/I<image_id>/mri/brainmask.mgz --reg template.reg.lta --s I<image_id> --surfs`

## 3. RoI analysis

Template:
`mri_gtmpvc --i [path to pet image] --reg template.reg.lta --psf [FWHM] --seg gtmseg.mgz --default-seg-merge --auto-mask 1 .01 --mgx .01 --o gtmpvc.output`

Example:
`mri_gtmpvc --i /mnt/d/AD/ADNI/processed_image/PET/<subject_id>/I<image_id>.nii --reg template.reg.lta --psf 6 --seg gtmseg.mgz --default-seg-merge  --auto-mask 1 .01 --mgx .01 --o gtmpvc.output`
Example2:
`mri_gtmpvc --i /mnt/d/AD/AIBL/image2/PET/2/I<image_id>.nii --reg template.reg.lta --psf 6 --seg gtmseg.mgz --default-seg-merge  --auto-mask 1 .01 --mgx .01 --o gtmpvc.output`

 - `--psf FWHM` is the full-width/half-max of the the point-spread function (PSF) of the scanner as measured in image space (also known as the burring function). The blurring function depends on the scanner and reconstruction method; here it is modeled as an isotropic Gaussian filter of the given FWHM. Eg, an HR+ is typically about 6mm. This parameter has nothing to do with applying smoothing. Set this to 0 to turn off PVC. If you don't know what to set this to, ask your PET physicist.
- `--seg gtmseg.mgz` is the segmentation created with gtmseg
- `--default-seg-merge` will merge several segmentations, eg, all the ventricular CSF segments will be merged into one ROI
- `--auto-mask 1 .01` will create a mask to exclude voxels from the analysis (saves time). Output volumes will be reduced to a bounding box around this mask (saves space)
- `--mgx .01` Run Muller-Gartner analysis. 01 is the GM threshold. Only necessary if you want to do a voxel-wise analysis.
- `--o gtmpvc.output` This is the output folder.