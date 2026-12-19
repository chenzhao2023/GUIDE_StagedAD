#!/usr/bin/env bash
# Unzip the NACC amyloid PET downloads, one folder per PET image id:
#   nacc_dl/NACC_PET_ZIP/SCAN_<NACCID>_<pet_image_id>_<description>.zip -> nacc_dl/NACC_PET/<pet_image_id>/*.dcm
# The zips hold flat DICOM slices whose names do not carry the image id, hence one folder each.
#
#   unzip_nacc_pet.sh [-j JOBS]     (default 8 zips at a time)
#
# Each zip is extracted into <pet_image_id>.partial and renamed when complete, so an
# interrupted run can be repeated: finished folders are skipped, partial ones redone.
# The zips are left in place.
set -eu
ZIPDIR=/app/data/nacc_data/nacc_dl/NACC_PET_ZIP
OUT=/app/data/nacc_data/nacc_dl/NACC_PET
JOBS=8
while getopts j: o; do case $o in j) JOBS=$OPTARG ;; *) exit 2 ;; esac; done

one() {
    local zip=$1 out=$2 id
    id=$(basename "$zip" | sed -E 's/^SCAN_NACC[0-9]+_(I[0-9]+)_.*\.zip$/\1/')
    [[ $id =~ ^I[0-9]+$ ]] || { echo "SKIP unexpected name: $zip"; return 0; }
    [ -d "$out/$id" ] && return 0
    command rm -rf -- "${out:?}/$id.partial"
    # -n: never overwrite, -q: quiet; unzip checks every CRC and fails on a bad member
    if unzip -q -n "$zip" -d "$out/$id.partial"; then
        command mv -- "$out/$id.partial" "$out/$id"
    else
        echo "FAIL $zip"
        command rm -rf -- "${out:?}/$id.partial"
    fi
}
export -f one

mkdir -p "$OUT"
find "$ZIPDIR" -maxdepth 1 -name 'SCAN_NACC*_I*.zip' -print0 |
    xargs -0 -P "$JOBS" -I{} bash -c 'one "$1" "$2"' _ {} "$OUT"
# the zips store the DICOMs as 600; make them readable for other users (and rsync as them)
chmod -R u+rwX,go+rX "$OUT"
echo "folders: $(find "$OUT" -mindepth 1 -maxdepth 1 -type d -name 'I*' ! -name '*.partial' | wc -l)," \
     "unfinished: $(find "$OUT" -mindepth 1 -maxdepth 1 -name '*.partial' | wc -l)"
