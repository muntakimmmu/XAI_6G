#!/usr/bin/env bash
# Verify that this archive reproduces the paper, byte for byte where that is meaningful.
#   bash scripts/verify_reproduction.sh            quick check (about a minute)
#   bash scripts/verify_reproduction.sh eval       + re-evaluate seed 42 under Protocols A and B (under a minute)
#   bash scripts/verify_reproduction.sh train      + retrain IMBANG seed 42 and compare its checkpoint (about 3 min)
#   bash scripts/verify_reproduction.sh all        everything above
# Steps:
#   1. integrity: every file shipped in the archive matches MANIFEST.sha256;
#   2. tables and figures: regenerated from the per-seed results with SOURCE_DATE_EPOCH=0 and compared
#      with checks/outputs.sha256 (LaTeX tables are text; PDF figures are byte-identical given the
#      fixed timestamp and the same Matplotlib version);
#   3. evaluation (optional): Protocols A and B for seed 42 recomputed from the included checkpoints and
#      compared with results/full/ (bit-identical up to last-digit rounding, relative tolerance 1e-9);
#   4. training (optional): IMBANG seed 42 retrained into a scratch directory; champion.pt must be
#      bit-identical to runs/inline/span/seed42/champion.pt.
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-quick}
export SOURCE_DATE_EPOCH=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
FAIL=0
pass() { echo "  PASS  $1"; }
fail() { echo "  FAIL  $1"; FAIL=1; }

echo "[1] archive integrity"
if sha256sum --quiet -c MANIFEST.sha256; then pass "all files match MANIFEST.sha256"; else fail "MANIFEST.sha256"; fi

echo "[2] tables and figures"
rm -rf outputs
bash scripts/reproduce_tables_figures.sh > "$TMP/assets.log" 2>&1 || { cat "$TMP/assets.log"; fail "asset scripts"; }
if sha256sum --quiet -c checks/outputs.sha256; then
  pass "$(wc -l < checks/outputs.sha256) table and figure files identical"
else
  n=$(sha256sum -c checks/outputs.sha256 2>/dev/null | grep -c ': FAILED')
  tex=$(sha256sum -c checks/outputs.sha256 2>/dev/null | grep ': FAILED' | grep -vc '\.pdf: FAILED')
  if [ "$tex" -eq 0 ]; then
    echo "  NOTE  $n figure PDF(s) differ: usually a different Matplotlib version (tested: $(cat checks/versions.txt | tr '\n' ' '))."
    echo "        The underlying numbers are checked through the LaTeX tables, which all match."
  else
    fail "$tex table file(s) differ"
  fi
fi

if [ "$MODE" = eval ] || [ "$MODE" = all ]; then
  echo "[3] re-evaluation of seed 42 (Protocols A and B, methods of results/full)"
  # Protocol A runs first, as in the original evaluation, because Sentinel's random-action heuristics
  # carry their random generator from one protocol to the next.
  python scripts/evaluate.py --protocols AB --seeds 42 --out "$TMP/eval" \
    --methods span span_nosafe span_cgrpo span_cgrpo_safe span_entropy span_abscost nscsd ppo maxmc_only \
    > "$TMP/eval.log" 2>&1 || { tail -5 "$TMP/eval.log"; fail "evaluation"; }
  # without Sentinel's checkpoints Protocol A is skipped, so the random-action heuristics start from a
  # different generator state in Protocol B and are left out of the comparison
  IGNORE=""; [ -f "$TMP/eval/protocolA_by_seed.csv" ] || IGNORE="Random ShieldOnly"
  for P in A B; do
    if [ -f "$TMP/eval/protocol${P}_by_seed.csv" ]; then
      python scripts/verify_compare.py results/full/protocol${P}_by_seed.csv "$TMP/eval/protocol${P}_by_seed.csv" $IGNORE \
        && pass "Protocol $P, seed 42, all defenders agree" || fail "Protocol $P re-evaluation"
    else
      echo "  SKIP  Protocol $P (needs Sentinel's checkpoints; see README)"
    fi
  done
fi

if [ "$MODE" = train ] || [ "$MODE" = all ]; then
  echo "[4] retraining IMBANG, seed 42"
  python scripts/train.py --method span --seed 42 --out "$TMP/train" > "$TMP/train.log" 2>&1 || { tail -5 "$TMP/train.log"; fail "training"; }
  a=$(sha256sum runs/inline/span/seed42/champion.pt | cut -d' ' -f1)
  b=$(sha256sum "$TMP"/train/inline/span/seed42/champion.pt 2>/dev/null | cut -d' ' -f1)
  [ "$a" = "$b" ] && pass "champion.pt bit-identical ($a)" || fail "champion.pt differs"
fi

echo
[ $FAIL -eq 0 ] && echo "verification passed" || echo "verification FAILED"
exit $FAIL
