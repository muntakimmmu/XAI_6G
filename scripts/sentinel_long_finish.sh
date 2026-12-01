#!/usr/bin/env bash
# Usage: bash scripts/sentinel_long_finish.sh   (alternative to sentinel_long_resume.sh near the end of the queue)
# Finish the queue: all unfinished 1.35M jobs at once, then the 0.2M retrains whenever fewer than
# 4 training processes run. Uses job() from scripts/sentinel_long_resume.sh (skips DONE, resumes snapshots).
cd "$(dirname "$0")/.."
export ROOT=$PWD BR=claude/compassionate-edison-m159ba D=runs_rev/sentinel_long OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
eval "$(sed -n '/^job() {/,/^}/p' scripts/sentinel_long_resume.sh)"
for s in $(seq 42 51); do [ -f $D/long_seed$s/DONE ] || { job long 13500 $s & sleep 5; }; done
for s in $(seq 42 51); do
  [ -f $D/check_seed$s/DONE ] && continue
  while [ "$(pgrep -fc scripts/sentinel_long.py)" -ge 4 ]; do sleep 30; done
  job check 2000 $s &
  sleep 20
done
wait
echo "ALL JOBS FINISHED"
