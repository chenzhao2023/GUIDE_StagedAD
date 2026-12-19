# PUP for PET image processing

1. Download the repo from Github @ https://github.com/ysu001/PUP


# 1. OASIS 3 dataset
 
OASIS dataset is well orginzed, see data_processing_mri_pet_oasis.ipynb
 
 
`data_processing_mri_aibl.ipynb`
 
 
# 2. AIBL dataset
 
AIBL dataset for data_processing_mri_aibl.ipynb
 
PUP docker create method: `docker run -it -v /media:/media --name pup pup-container:latest`
 
Software install: `dnf install tmux`
 
create docker container then go to /app/, `cp /path/to/data/staged_gm/pup_files/* .` (copy FreesurferLUT)
 
multi-process: using tmux (Rocky linux: dnf install tmux)
 
copy suvr files: `cp -n *.txt /path/to/data/staged_gm/data/aibl/pup/pet_proc/`
 
**Note**: always go to /app then run the scripts for PUP, then it will create a folder under /app/pet_proc
 
# 3. ADNI dataset
 
ADNI dataset for data_processing_mri_pet_adni.ipynb
 
 
copy suvr files: `cp -n *.txt /path/to/data/staged_gm/data/adni/pup/pet_proc/`

