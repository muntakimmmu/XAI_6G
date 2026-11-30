#!/usr/bin/env bash
# Regenerate every table and figure from the included per-seed results (no training, about a minute).
# Output goes to outputs/{icc,nl,coml,coml/supp,tnsm}/.
set -euo pipefail
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-0}   # fixed PDF timestamps, so figures are byte-identical
cd "$(dirname "$0")/.."
python scripts/icc_assets.py                 # 80-checkpoint mechanism figure
python scripts/nl_assets.py                  # training dynamics and operating curve
python scripts/concept_example.py --plot     # cancellation example (one probe group)
python scripts/coml_assets.py                # main results, reference ablation, generalisation
python scripts/supp_assets.py                # extended tables and figures
python scripts/tnsm_assets.py                # two-column tables and figures of the journal version
echo "tables and figures written to outputs/"
