#!/usr/bin/env bash
# Batch recon-all (FreeSurfer 8.2.0) over the cohort's MRI sessions. SynthSeg and
# SynthMorph run on the GPU by default, everything else on the CPU.
#
#   run_freesurfer.sh -j JOBS -t THREADS [-n MAX] [-g TAG] [-u HH:MM] [-C]
#
#   -j  sessions running at once            (default 8)
#   -t  recon-all -threads per session      (default 3); keep JOBS x THREADS <= 24
#   -C  CPU only, GPU left free. CPU SynthSeg needs 23 GB of RAM, so use -j 3 -t 8.
#       GPU and CPU results agree to 1 voxel in 1.27 million (see PIPELINE.md)
#   -G  GPU mode (the default; kept for older command lines)
#   -n  stop after starting MAX sessions    (default: all)
#   -g  tag for the resource trace file     (default j<JOBS>_t<THREADS>)
#   -u  HH:MM, finish around this time: stop launching once the median session
#       wall time at this -j/-t (from batch_progress.tsv) no longer fits
#
# Sessions and their T1w files come from cohort/freesurfer_jobs.sh, built from
# cohort/pairs.csv by build_freesurfer_jobs.py (2D slabs, extra echoes and runs on
# a different voxel grid are already left out there). A session whose
# scripts/recon-all.log says "finished without error" is skipped, so re-running
# resumes. An unfinished output directory is deleted and the session redone.
#
# Touch log/freesurfer_log/STOP to stop launching new sessions; running ones finish.
# A STOP written by -u is removed when the batch ends; one from the memory or disk guard stays.
#
# Logs (log/freesurfer_log/):
#   batch_progress.tsv     one line per finished session
#   failed.txt             mr_id of failed sessions
#   batch.log              driver messages
#   resources_<tag>.tsv    CPU / RAM / swap / GPU every 5 s
#   failed/<mr_id>.out     recon-all terminal output, kept only on failure

# FreeSurfer's setup scripts read unset variables, so source them before set -u
source /etc/profile.d/freesurfer.sh
# The wrappers in /opt/fs_gpu/bin let one session at a time into SynthSeg,
# SynthMorph and SynthStrip (gpu.lock). Needed on CPU too: there SynthSeg alone
# peaks at about 23 GB of RAM.
source /opt/fs_gpu/env.sh
set -u
# Several sessions share the CPU: idle OpenMP threads must sleep, not spin. With
# spinning, -j 8 -t 8 (64 threads on 24) made mri_em_register cost 4-10x its CPU time.
export OMP_WAIT_POLICY=PASSIVE

# Another dataset can reuse this runner by setting FS_ROOT (outputs in $FS_ROOT/fs,
# logs in $FS_ROOT/log/freesurfer_log), FS_JOBFILE and FS_ID_RE, e.g. nacc_data/scripts/run_freesurfer_nacc.sh
ROOT=${FS_ROOT:-/app/data/oasis_data}
D=$ROOT/oasis_dl
JOBFILE=${FS_JOBFILE:-$D/cohort/freesurfer_jobs.sh}
# session ids the runner may delete and redo; anything else is refused
ID_RE=${FS_ID_RE:-'^OAS3[0-9]{4}_MR_d[0-9]+$'}
export SUBJECTS_DIR=$ROOT/fs
LOGDIR=$ROOT/log/freesurfer_log
PROGRESS=$LOGDIR/batch_progress.tsv
STOPFILE=$LOGDIR/STOP

log() { echo "$(date '+%F %T') $*" >> "$LOGDIR/batch.log"; }

finished() { grep -q 'finished without error' "$SUBJECTS_DIR/$1/scripts/recon-all.log" 2>/dev/null; }

run_one() {
    local id=$1 threads=$2 jobs=$3
    [ -e "$STOPFILE" ] && return 0
    finished "$id" && return 0
    # disk guard: a finished session takes about 430 MB; never start one on a nearly full disk
    local free_gb=$(df -BG --output=avail "$SUBJECTS_DIR" | tail -1 | tr -dc 0-9)
    if [ "$free_gb" -lt 30 ]; then
        [ -e "$STOPFILE" ] || { echo "disk guard" > "$STOPFILE"; log "disk guard: ${free_gb} GB free, created STOP"; }
        return 0
    fi
    if [ -e "$SUBJECTS_DIR/$id" ]; then
        # never let a malformed id turn this into a removal of SUBJECTS_DIR itself
        [[ $id =~ $ID_RE ]] || { log "FAIL  refusing to delete unexpected name '$id'"; return 0; }
        command rm -rf -- "${SUBJECTS_DIR:?}/$id"
        log "deleted unfinished $id"
    fi
    local args=() f gpuopt=() device=cpu
    [ "${USE_GPU:-0}" = 1 ] && { gpuopt=(-gpu); device=gpu; }
    for f in $(awk -v id="$id" '$1 == "job" && $2 == id {for (i = 3; i <= NF; i++) print $i}' "$JOBFILE"); do
        args+=(-i "$f")
    done
    if [ ${#args[@]} -eq 0 ]; then log "FAIL  $id not in $JOBFILE"; echo "$id" >> "$LOGDIR/failed.txt"; return 0; fi
    mkdir -p "$LOGDIR/running" "$LOGDIR/failed"
    local out=$LOGDIR/running/$id.out tm=$LOGDIR/running/$id.time
    local start=$(date '+%F %T') t0=$(date +%s) rc status attempt
    log "start $id ($(( ${#args[@]} / 2 )) runs)"
    for attempt in 1 2; do
        /usr/bin/time -f '%e\t%U\t%S\t%M' -o "$tm" \
            recon-all -s "$id" "${args[@]}" -all -threads "$threads" "${gpuopt[@]}" > "$out" 2>&1
        rc=$? status=ok
        finished "$id" && break
        status=fail
        # SynthSeg occasionally runs out of GPU memory (22.5 of 24 GB); that is not
        # about the data, so start this session over once right away
        [ $attempt = 1 ] && grep -q ResourceExhaustedError "$out" || break
        log "retry $id: GPU out of memory"
        command rm -rf -- "${SUBJECTS_DIR:?}/$id"
    done
    local wall=$(( $(date +%s) - t0 )) cpu=NA maxrss=NA
    if [ -s "$tm" ]; then
        cpu=$(awk -F'\t' 'END{printf "%.0f", $2+$3}' "$tm")
        maxrss=$(awk -F'\t' 'END{printf "%.0f", $4/1024}' "$tm")
    fi
    printf '%s\t%s\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$jobs" "$threads" "$start" "$wall" "$cpu" "$maxrss" \
        "$(( ${#args[@]} / 2 ))" "$status" "$rc" "$device" >> "$PROGRESS"
    if [ $status = ok ]; then
        command rm -f "$out" "$tm"
        log "done  $id ${wall}s"
    else
        command mv -f "$out" "$LOGDIR/failed/$id.out"; command rm -f "$tm"
        echo "$id" >> "$LOGDIR/failed.txt"
        log "FAIL  $id rc=$rc, see failed/$id.out"
    fi
}

sample_resources() {
    local trace=$1 prev cur
    local swap_total=$(free -m | awk '/Swap:/{print $2}')
    echo -e "time\tactive\tcpu_pct\tload1\tmem_used_MB\tmem_avail_MB\tswap_MB\tgpu_MB" > "$trace"
    prev=$(awk '/^cpu /{print $2+$3+$4+$5+$6+$7+$8, $5+$6}' /proc/stat)
    while :; do
        sleep 5
        cur=$(awk '/^cpu /{print $2+$3+$4+$5+$6+$7+$8, $5+$6}' /proc/stat)
        local pct=$(echo "$prev $cur" | awk '{t=$3-$1; i=$4-$2; printf "%.0f", (t>0 ? 100*(t-i)/t : 0)}')
        prev=$cur
        local used=$(free -m | awk '/Mem:/{print $3}') avail=$(free -m | awk '/Mem:/{print $7}')
        local swap=$(free -m | awk '/Swap:/{print $3}')
        local gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
        local active=$(ls "$LOGDIR/running/" 2>/dev/null | grep -c '\.out$')   # pgrep double-counts tcsh subshells
        echo -e "$(date +%T)\t$active\t$pct\t$(cut -d' ' -f1 /proc/loadavg)\t$used\t$avail\t$swap\t$gpu" >> "$trace"
        # memory guard: stop launching new sessions when RAM and swap are both nearly
        # exhausted (OOM ahead). Swap growth alone is not a signal: one CPU SynthSeg
        # (23 GB) makes the kernel page out about 4 GB of idle memory for ~30 s.
        if [ ! -e "$STOPFILE" ] && { [ "$avail" -lt 1500 ] || [ $(( swap_total - swap )) -lt 1500 ]; }; then
            echo "memory guard" > "$STOPFILE"; log "memory guard: avail=${avail}MB swap free=$(( swap_total - swap ))MB, created STOP"
        fi
        if [ -n "$STOP_AT" ] && [ ! -e "$STOPFILE" ] && [ "$(date +%s)" -ge "$STOP_AT" ]; then
            echo "until $UNTIL" > "$STOPFILE"; log "-u $UNTIL: no new sessions from now on, created STOP"
        fi
    done
}

if [ "${1:-}" = --one ]; then run_one "$2" "$3" "$4"; exit; fi

JOBS=8 THREADS=3 MAX=0 TAG="" UNTIL="" STOP_AT="" USE_GPU=1
while getopts j:t:n:g:u:GC o; do
    case $o in j) JOBS=$OPTARG ;; t) THREADS=$OPTARG ;; n) MAX=$OPTARG ;; g) TAG=$OPTARG ;; u) UNTIL=$OPTARG ;;
               G) USE_GPU=1 ;; C) USE_GPU=0 ;; *) exit 2 ;; esac
done
DEVICE=$([ $USE_GPU = 1 ] && echo gpu || echo cpu)
# exported for the --one children: -gpu or not, and whether the wrappers add -g
export USE_GPU FS_USE_GPU=$USE_GPU
[ $USE_GPU = 1 ] || export CUDA_VISIBLE_DEVICES=-1     # no TensorFlow step may touch the GPU
TAG=${TAG:-j${JOBS}_t${THREADS}_${DEVICE}}
mkdir -p "$LOGDIR" "$SUBJECTS_DIR"
[ -e "$PROGRESS" ] || printf 'mr_id\tjobs\tthreads\tstart\twall_s\tcpu_s\tmaxrss_MB\tn_runs\tstatus\trc\tdevice\n' > "$PROGRESS"
[ -e "$STOPFILE" ] && { echo "remove $STOPFILE first"; exit 1; }

[ -e "$JOBFILE" ] || { echo "$JOBFILE not found, run build_freesurfer_jobs.py first"; exit 1; }
todo=$(python3 -I - "$JOBFILE" "$SUBJECTS_DIR" <<'EOF'
import os, sys
jobfile, sd = sys.argv[1:]
for line in open(jobfile):
    if not line.startswith("job "):
        continue
    i = line.split()[1]
    log = f"{sd}/{i}/scripts/recon-all.log"
    if os.path.exists(log) and "finished without error" in open(log, errors="ignore").read()[-4000:]:
        continue
    print(i)
EOF
)
n_todo=$(echo "$todo" | grep -c .)
[ "$MAX" -gt 0 ] && todo=$(echo "$todo" | head -n "$MAX")
log "batch $TAG: jobs=$JOBS threads=$THREADS device=$DEVICE, $(echo "$todo" | grep -c .) of $n_todo remaining sessions"

if [ -n "$UNTIL" ]; then
    deadline=$(date -d "$UNTIL" +%s) || exit 2
    [ "$deadline" -le "$(date +%s)" ] && deadline=$(date -d "tomorrow $UNTIL" +%s)
    wall=$(awk -F'\t' -v j="$JOBS" -v t="$THREADS" -v dev="$DEVICE" \
               'NR > 1 && $9 == "ok" && $2 == j && $3 == t && $11 == dev {print $5}' "$PROGRESS" |
           sort -n | awk '{a[NR] = $1} END {print NR ? a[int((NR + 1) / 2)] : 3000}')
    STOP_AT=$(( deadline - wall ))
    log "-u $UNTIL: median session ${wall}s at -j $JOBS -t $THREADS on $DEVICE, last launch at $(date -d @$STOP_AT '+%F %T')"
fi

sample_resources "$LOGDIR/resources_$TAG.tsv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

echo "$todo" | grep . | xargs -P "$JOBS" -I{} "$0" --one {} "$THREADS" "$JOBS"
grep -qs '^until ' "$STOPFILE" && command rm -f "$STOPFILE"
log "batch $TAG finished"
