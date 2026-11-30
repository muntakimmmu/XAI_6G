#!/usr/bin/env bash
# Resumable driver for Sentinel retrained with its own code.
#   bash scripts/sentinel_long_resume.sh
# Jobs, seeds 42-51: 13,500 generations (1.35M learning windows, IMBANG's budget) and 2,000 generations
# (0.2M windows, Sentinel's published budget). The 0.2M retrains are the same-machine control:
# Sentinel's released run diverges from a retrain from generation 27 on (floating-point differences
# between machines), so the budget effect is measured between retrains.
# Interruptions: scripts/sentinel_long.py saves the complete training state every 250 generations and
# an interrupted job resumes from its last snapshot with an identical result. Each finished job
# writes DONE and is committed and pushed at once, so a fresh machine (git pull of the branch)
# resumes with only the missing jobs.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
BR=claude/compassionate-edison-m159ba
D=runs_rev/sentinel_long
mkdir -p $D/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# environment of a fresh machine: Sentinel's repository and its two extra Python dependencies
[ -d ../sentinel-ddos ] || git clone -q https://github.com/AliAlfatemi/sentinel-ddos ../sentinel-ddos
python -c "import tqdm, yaml" 2>/dev/null || python -m pip install -q tqdm pyyaml

job() {  # kind generations seed
  local kind=$1 gens=$2 seed=$3 out=$D/$1_seed$3
  [ -f $out/DONE ] && { echo "$kind seed $seed already done"; return; }
  [ -f $out/resume_state.pt ] || rm -rf $out      # keep a partial run that can be resumed
  if python scripts/sentinel_long.py --generations $gens --seeds $seed --out $out >> $D/logs/${kind}_seed$seed.log 2>&1; then
    date -u +%FT%TZ > $out/DONE
    rm -f $out/resume_state.pt
    ( flock 9
      git add -f $out $D/logs/${kind}_seed$seed.log
      git commit -q -m "Sentinel retrained for $gens generations, seed $seed

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LYhor7AU5c15tmH3K7mzvX"
      for i in 1 2 3 4; do git push -q origin $BR && break; git pull -q --no-rebase origin $BR; sleep $((2**i)); done
    ) 9>"$ROOT/$D/.gitlock"
    echo "$kind seed $seed exit 0"
  else
    echo "$kind seed $seed exit FAILED"
  fi
}
export -f job; export D BR ROOT
{ for s in $(seq 42 51); do echo "long 13500 $s"; done; for s in $(seq 42 51); do echo "check 2000 $s"; done; } | xargs -P 4 -L 1 bash -c 'job "$@"' _
echo "ALL JOBS FINISHED"
