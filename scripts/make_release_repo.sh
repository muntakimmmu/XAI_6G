#!/usr/bin/env bash
# Build the standalone open-source reproducibility repository for IMBANG.
#   bash scripts/make_release_repo.sh [target_dir]      (default: ../imbang-ddos)
# The target receives only what is needed to reproduce the paper: the library, the scripts,
# the tests, the per-seed results and the trained checkpoints. Paper sources are not included.
# Scripts are copied with their output root changed from paper/ to outputs/.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=$PWD
DST=${1:-../imbang-ddos}
METHODS="span span_nosafe span_cgrpo span_cgrpo_safe span_entropy span_abscost nscsd ppo grpo_vanilla maxmc_only
         ref_teacher ref_fixed ref_random ref_safe_random ppo_lag span_k02 span_k10 span_umild"
SCRIPTS="train.py run_all.sh evaluate.py span_report.py cliff_probe.py intensity_sweep.py human_in_loop.py
         mechanism_probe.py diagnostics.py icc_assets.py nl_assets.py safe_member_check.py supp_assets.py
         coml_assets.py tnsm_assets.py adaptive_attacker.py restoration_probe.py concept_example.py
         revision_eval.py count_windows.py sentinel_long.py sentinel_long_resume.sh sentinel_long_finish.sh"

mkdir -p "$DST"
# keep an existing .git (so the repository can be updated in place), replace everything else
find "$DST" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
mkdir -p "$DST"/{scripts,results,runs/inline}

cp -r nscsd tests "$DST"/
cp requirements.txt NOTICE "$DST"/
for s in $SCRIPTS; do
  sed -e 's#paper/#outputs/#g' "scripts/$s" > "$DST/scripts/$s"
done
chmod +x "$DST"/scripts/*.sh

# results: merged ten-seed files only
mkdir -p "$DST"/results/{full,human,ablation_ref,revision}
cp results/revision/*.csv results/revision/*.json "$DST"/results/revision/
cp results/full/*.csv results/full/*.md "$DST"/results/full/
cp results/human/*.csv results/human/*.md "$DST"/results/human/
cp results/ablation_ref/*.csv "$DST"/results/ablation_ref/
cp results/{cliff_probe_by_seed.csv,cliff_probe_final_by_seed.csv,CLIFF_PROBE.md,CLIFF_PROBE_FINAL.md} "$DST"/results/
cp results/{intensity_sweep_by_seed.csv,safe_member_check_by_seed.csv,mechanism_probe.csv,MECHANISM.md,DIAGNOSTICS.md} "$DST"/results/
cp results/{reproduction.csv,headroom.csv,compute_timing_by_seed.csv,concept_example.json} "$DST"/results/
cp results/{safe_member_check_upstream_by_seed.csv,restoration_probe_by_seed.csv,adaptive_attacker_by_seed.csv} "$DST"/results/

for m in $METHODS; do cp -r runs/inline/$m "$DST"/runs/inline/; done
# IMBANG at reduced learning budgets (0.2M and 0.6M windows), used by revision_eval.py
for b in b200k b600k; do mkdir -p "$DST"/runs_rev/$b/inline; cp -r runs_rev/$b/inline/span "$DST"/runs_rev/$b/inline/; done
# Sentinel retrained with its own code for 2,000 and 13,500 generations (scripts/sentinel_long.py):
# checkpoints, validation logs and metrics; resume snapshots and console logs are not shipped
mkdir -p "$DST"/runs_rev/sentinel_long
# only the evaluated defender checkpoints (best composite, lowest outage, final) and the logs
for d in runs_rev/sentinel_long/{check,long}_seed*; do
  s=${d##*_seed}; o="$DST"/runs_rev/sentinel_long/$(basename $d)
  mkdir -p "$o"/models
  cp $d/*.csv $d/config.yaml $d/DONE "$o"/
  for m in best_benchmark_defender best_safety_defender defender; do cp $d/models/${m}_seed$s.pt "$o"/models/; done
done

cp release/README.md release/LICENSE release/CITATION.cff release/gitignore.txt "$DST"/
mv "$DST"/gitignore.txt "$DST"/.gitignore
cp release/reproduce_tables_figures.sh release/verify_reproduction.sh release/verify_compare.py "$DST"/scripts/
chmod +x "$DST"/scripts/*.sh

find "$DST" \( -name __pycache__ -o -name '*.pyc' -o -name .running -o -name .pytest_cache \) -prune -exec rm -rf {} +
# expected hashes: regenerate every table and figure inside the release tree, with a fixed timestamp
(cd "$DST" && rm -rf outputs && SOURCE_DATE_EPOCH=0 bash scripts/reproduce_tables_figures.sh > /dev/null)
mkdir -p "$DST"/checks
(cd "$DST" && find outputs -type f | LC_ALL=C sort | xargs sha256sum > checks/outputs.sha256 && rm -rf outputs)
python -c "import sys,torch,numpy,pandas,sklearn,scipy,matplotlib as m;print('python',sys.version.split()[0]);[print(x.__name__,x.__version__) for x in (torch,numpy,pandas,sklearn,scipy,m)]" > "$DST"/checks/versions.txt
find "$DST" \( -name __pycache__ -o -name '*.pyc' \) -prune -exec rm -rf {} +
# integrity manifest of every shipped file (excluding git metadata and the manifest itself)
(cd "$DST" && find . -type f ! -path './.git/*' ! -name MANIFEST.sha256 | LC_ALL=C sort | sed 's#^\./##' | xargs sha256sum > MANIFEST.sha256)
echo "release tree written to $DST ($(du -sh "$DST" --exclude=.git | cut -f1))"
