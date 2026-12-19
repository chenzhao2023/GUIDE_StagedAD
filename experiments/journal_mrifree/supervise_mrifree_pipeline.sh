#!/bin/bash
# Keeps the MRI-free PET experiments going to the end without a Claude session:
#   1. waits for the running pipeline(s), then reruns the pipeline over all four cohorts (finished
#      work is skipped, missing or failed runs are retried, gates and evaluations are recomputed),
#      up to 3 times, and writes the summary tables;
#   2. waits for the random search, then restarts it for whatever is missing, up to 3 times.
# Start detached:  setsid nohup supervise_mrifree_pipeline.sh > .../supervise.log 2>&1 < /dev/null &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f paths.sh ]; do cd ..; done; pwd)/paths.sh"
cd $GUIDE_ROOT
PY=$GUIDE_PYTHON
M=$GUIDE_JOURNAL
L=$GUIDE_RUNS/mrifree_pet
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
wait_for() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }
n_guide() { ls $L/checkpoints_v7_cvae_joint/*/results.json 2>/dev/null | wc -l; }
n_base()  { ls $L/baselines/*/*/*/results.json 2>/dev/null | wc -l; }
n_search(){ ls $L/grid_search_udd/cfg*/results.json 2>/dev/null | wc -l; }

say "supervisor started"
wait_for "run_mrifree_pet_pipeline.sh"
for try in 1 2 3; do
  # a run killed between training and testing has a history but no results: make it run again
  for d in $L/checkpoints_v7_cvae_joint/*/; do
    [ -f "$d/training_history.csv" ] && [ ! -f "$d/results.json" ] && mv -f "$d/training_history.csv" "$d/training_history.partial.csv"
  done
  say "pipeline pass $try (have GUIDE $(n_guide)/80, baselines $(n_base)/640)"
  PARALLEL=4 $M/run_mrifree_pet_pipeline.sh > $L/pipeline_run_final_pass$try.log 2>&1
  tail -1 $L/pipeline_run_final_pass$try.log | grep -q "ALL OK" && [ "$(n_guide)" -ge 80 ] && [ "$(n_base)" -ge 640 ] && break
done
say "pipeline: GUIDE $(n_guide)/80, baselines $(n_base)/640, $(tail -1 $L/pipeline_run_final_pass$try.log)"
$PY -I $M/summarize_mrifree_pet_pipeline.py > $L/results/summary.txt 2>&1 && say "summary OK" || say "summary FAILED"
$PY -I $M/compare_mrifree_ranks_vs_thesis.py > $L/results/rank_vs_thesis.txt 2>&1 && say "rank comparison OK" || say "rank comparison FAILED"
say "PIPELINE STAGE DONE"

wait_for "^bash -c COHORTS_LIST=|^$PY -I $M/run_gridsearch_udd_mrifree.py"
for try in 1 2 3; do
  [ "$(n_search)" -ge 5020 ] && break
  say "search pass $try (have $(n_search)/5020)"
  $PY -I $M/run_gridsearch_udd_mrifree.py --cohorts aibl nacc oasis >> $L/grid_search_udd_run.log 2>&1
  $PY -I $M/run_gridsearch_udd_mrifree.py --cohorts adni >> $L/grid_search_udd_run.log 2>&1
done
say "SEARCH STAGE DONE ($(n_search)/5020)"
