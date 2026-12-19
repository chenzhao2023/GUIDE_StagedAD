# if you have the container pup-2026:v1.0 I make it should be all setup and ready to go you can skip step 1-6

# 1.We need to use the pup-container.tar to create a docker images:

` docker load -i pup-container.tar`
` docker run -d --name step_check pup-container:latest`

# 2.We need to remove all the file under the container /app/:

` rm -rf /app/*`

# 3.We need to copy the folder into the container /app, you need to switch step_check to your container name:

`docker cp /path/to/drive/PET_Processing/PUP-master/. step_check:/app/`

# 4.To be able to use ecat, you need to cd to this container path /app/4dfp/ecat, under this folder it will have a libecat7-1.5.tgz, unzip this.

` tar -zxvf libecat7-1.5.tgz`

` dnf install -y 'dnf-command(config-manager)'`
` dnf config-manager --set-enabled crb`
` yum install -y libtirpc-devel`

` rm -rf /usr/include/rpc`

` mkdir -p /usr/include/rpc`

` echo "#include <netdb.h>" > /usr/include/rpc/netdb.h`

`cp -n /usr/include/tirpc/rpc/* /usr/include/rpc/ 2>/dev/null || true`

` ln -sf /usr/include/tirpc/netconfig.h /usr/include/netconfig.h`

`./make_nil-tools.csh`

# 5. We need to complie two file ecat_header.o and ecatto4dfp.o

### compile ecat_header.o

`gcc -c -I. -Ilibecat7-1.5/src -O ecat_header.c -o ecat_header.o`

### compile ecatto4dfp.o

`gcc -c -O -I. -Ilibecat7-1.5/src -Ilibecat7-1.5/utils -I../TRX ecatto4dfp.c -o ecatto4dfp.o`

### assemble ecat_header

`gcc -I. -Ilibecat7-1.5/src -O -o ecat_header ecat_header.o libecat7-1.5/src/*.o -ltirpc -lm`

### assemble ecatto4dfp

`gcc -O -I. -Ilibecat7-1.5/src -Ilibecat7-1.5/utils -I../TRX -o ecatto4dfp \ ecatto4dfp.o libecat7-1.5/src/*.o \ ../TRX/endianio.o ../TRX/Getifh.o ../TRX/Inithdr.o ../TRX/rec.o \-ltirpc -lm `

### move it to bin

`cp -f ecat_header ecatto4dfp /usr/local/bin/`

### Now we good to go for ecat file.

### I have example for the .param file petI<image_id> is for ecat (petI<image_id> is for hrrt)

`run ./scripts/petproc petI<image_id>.param`

it will generate file to pet_proc

---

### for hrrt it will be different, we need to gerated a file .hdr (cause the data we get don't have that) I have a example there

/app/data/PET_Data/I<image_id>/master.hdr

### we can see something like this:

!INTERFILE :=
total number of data sets = 12
data set[1]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102121415_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102121415_S28980_I<image_id>.i}
data set[2]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102129212_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102129212_S28980_I<image_id>.i}
data set[3]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102138025_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102138025_S28980_I<image_id>.i}
data set[4]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102147290_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102147290_S28980_I<image_id>.i}
data set[5]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102157165_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102157165_S28980_I<image_id>.i}
data set[6]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102207040_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102207040_S28980_I<image_id>.i}
data set[7]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102214212_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102214212_S28980_I<image_id>.i}
data set[8]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102222243_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102222243_S28980_I<image_id>.i}
data set[9]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102229134_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102229134_S28980_I<image_id>.i}
data set[10]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102236525_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102236525_S28980_I<image_id>.i}
data set[11]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102308306_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102308306_S28980_I<image_id>.i}
data set[12]:={0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102325462_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102325462_S28980_I<image_id>.i}
!END OF INTERFILE :=

the index is coming from the frame cloum in .i.hdr file
and this one for example {0, .i.hdr(the header file), .i (the raw data)}
{0,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102325462_S28980_I<image_id>.i.hdr,ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102325462_S28980_I<image_id>.i}

also within these header file (the .i.hdr, for exmaple ADNI_032_S_0095_PET_ADNI_Brain_PET__Raw_br_raw_20070327102325462_S28980_I<image_id>.i.hdr)
we need to change few thing:

1.we can see something like:

scaling factor (mm/pixel) [1] := 1.218750
scaling factor (mm/pixel) [2] := 1.218750
scaling factor (mm/pixel) [3] := 1.218750

need to change that to
scaling [1] = 1.218750
scaling [2] = 1.218750
scaling [3] = 1.218750

2.decay factor:

we got
decay correction factor := 1.328535
decay correction factor2 := 1.015865

change to
decay correction factor = 0,0,1.328535
decay_factor_two = 1.015865

3.duration:

we got
image duration := 300
image relative start time := 0

change to
slice duration = 0,0,300
acquisition start time = 0,0,0

# 6.Save that to a images

docker commit [cointainer id] pup_refine:v1.0

# 7.Mount data and a pet_proc output to the container

## !!! replace '/path/to/drive/ANDI_Data/data/' with your data path, and keep the :/app/data

## !!! replace '/path/to/pet_proc/' with a place you want to proceesed file to be (recomment size larger than 2tb, I processed 841 object if you have less object is ok that file is smaller, and don't mount it to your system storage)

### Example:

`docker load -i PUP.tar`

`docker run -it -v /path/to/drive/ANDI_Data/data/:/app/data/ -v /path/to/pet_proc/:/app/pet_proc/ --name PUP pup_refine:v1.0`

# 8.Setup python if the container don't have it

# here is the python setup you need

python == 3.11.13

## we need to install the wheel before we do the install in the requirements

pip install --upgrade pip setuptools wheel
pip install numpy==1.26.4
pip install pyradiomics==3.0.1 --no-build-isolation

pip install -r requirements.txt

## after the installing we can go to /app/data/data_processing_mri_pet_adni_test.ipynb

### after this it will generate .param file that needed for the sh, should be under pup/pup_params, if not check other location

### it will also generate script to run from shsh1-4, we can use command like this to run, but for this one I redirect the log to void(I suggest you do this too, because this is going to generate a bunch of text, and you don't want that).

## 9.!! recomment run one each times

nohup /app/data/shsh1.sh > /dev/null 2>&1 &
nohup /app/data/shsh2.sh > /dev/null 2>&1 &
nohup /app/data/shsh3.sh > /dev/null 2>&1 &
nohup /app/data/shsh4.sh > /dev/null 2>&1 &

## This is need for comment like "top", check if the sh is running or not

dnf install procps-ng

# Few question may occur during the process

1. In the code base, there is one part of the code, that will add a character 'n' to the end of the param file, and this will generate error when you try to run it again, you can fix that by regenerate the param again to fix that
2. Some of the file may have miss segment like left vessel, there is nothing you can do.
3. Here is some file position:
   .param will go under app/pup/pup_params
   pet_proc will go under app/pet_proc
   sh file will go under app/data/shsh[1-4].sh
4. Example param are petI<image_id>.param and petI<image_id>.param, I put it out just to show that this is a showcase

petI<image_id>.param is a showcase for ecat, and petI<image_id> is a showcase for hrrt

5. Hrrt are needed to be preprocess, is in the ipynb 2.3 process HRRT
6.
