#!/usr/bin/env bash
# Build the IEEE TNSM submission bundle:
#   dist/IMBANG_TNSM_submission.zip containing
#     IMBANG_TNSM_overleaf.zip       Overleaf project (manuscript + supplementary)
#     IMBANG_reproducibility.zip     code, per-seed results, checkpoints, verification script
#     IMBANG_TNSM_manuscript.pdf, IMBANG_TNSM_supplementary.pdf, README.txt, SHA256SUMS.txt
# The Overleaf sources follow the official IEEE Transactions template (IEEEtran.cls V1.8b,
# bare_jrnl_new_sample4.tex): the class file is shipped with the project and the bibliography is
# inlined from the BibTeX output, as in the template's "Simple References" section.
# Requires a release tree built by scripts/make_release_repo.sh (default ../imbang-ddos).
set -euo pipefail
cd "$(dirname "$0")/.."
REL=${1:-../imbang-ddos}
B=dist/IMBANG_TNSM_submission
TEX=paper/tnsm
CLS=$TEX/IEEEtran.cls   # official IEEE Transactions template class (2023-02-27 revision of V1.8b)
rm -rf "$B" "$B.zip"; mkdir -p "$B"/overleaf

# 1. compile once with BibTeX to obtain the .bbl files
for d in imbang_tnsm imbang_tnsm_supplementary; do
  (cd $TEX && pdflatex -interaction=nonstopmode $d >/dev/null && bibtex $d >/dev/null \
     && pdflatex -interaction=nonstopmode $d >/dev/null && pdflatex -interaction=nonstopmode $d >/dev/null)
done

# 2. sources, with the bibliography inlined
O=$B/overleaf
cp $TEX/{refs.bib,numbers.tex,netpics.tex} $TEX/fig_*.tex $TEX/tab_*.tex "$O"/
cp -r $TEX/figures $TEX/supp "$O"/
cp "$CLS" "$O"/IEEEtran.cls
for d in imbang_tnsm imbang_tnsm_supplementary; do
  python3 - "$TEX/$d.tex" "$TEX/$d.bbl" "$O/$d.tex" <<'PY'
import sys
src, bbl, dst = sys.argv[1:]
s = open(src).read()
old = "\\bibliographystyle{IEEEtran}\n\\bibliography{refs}\n"
assert old in s, "bibliography commands not found"
s = s.replace(old, "% References generated with BibTeX (IEEEtran style) from refs.bib and inlined.\n" + open(bbl).read())
open(dst, "w").write(s)
PY
done

# 3. compile the Overleaf folder in isolation and check it
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cp -r "$O"/. "$T"/
for d in imbang_tnsm imbang_tnsm_supplementary; do
  (cd "$T" && pdflatex -interaction=nonstopmode $d >/dev/null && pdflatex -interaction=nonstopmode $d >/dev/null)
  ! grep -q '^!' "$T/$d.log" || { echo "LaTeX errors in $d"; exit 1; }
  ! grep -q 'undefined' "$T/$d.log" || { echo "undefined references in $d"; exit 1; }
  echo "$d: $(pdfinfo "$T/$d.pdf" | awk '/Pages/{print $2}') pages"
done
cp "$T"/imbang_tnsm.pdf "$B"/IMBANG_TNSM_manuscript.pdf
cp "$T"/imbang_tnsm_supplementary.pdf "$B"/IMBANG_TNSM_supplementary.pdf
(cd "$O" && TZ=UTC zip -X -q -r -9 "$OLDPWD/$B/IMBANG_TNSM_overleaf.zip" .)
rm -rf "$O"

# 4. reproducibility archive (no git metadata, no generated outputs)
rm -rf "$REL"/outputs
(cd "$(dirname "$REL")" && TZ=UTC zip -X -q -r -9 "$OLDPWD/$B/IMBANG_reproducibility.zip" "$(basename "$REL")" \
   -x "$(basename "$REL")/.git/*" "$(basename "$REL")/outputs/*" '*/__pycache__/*')

# 5. readme, checksums, zip
cp release/SUBMISSION_README.txt "$B"/README.txt
(cd "$B" && find . -type f ! -name SHA256SUMS.txt | LC_ALL=C sort | sed 's#^\./##' | xargs sha256sum > SHA256SUMS.txt)
(cd dist && TZ=UTC zip -X -q -r -9 IMBANG_TNSM_submission.zip IMBANG_TNSM_submission)
# 6. validate every layer
python3 - "$B.zip" <<'PY'
import io, sys, zipfile
outer = zipfile.ZipFile(sys.argv[1])
assert outer.testzip() is None, "outer zip corrupt"
names = outer.namelist()
for inner in ("IMBANG_TNSM_overleaf.zip", "IMBANG_reproducibility.zip"):
    n = next(x for x in names if x.endswith(inner))
    z = zipfile.ZipFile(io.BytesIO(outer.read(n)))
    assert z.testzip() is None, inner + " corrupt"
    print(f"  {inner}: {len(z.namelist())} entries, OK")
print(f"  outer: {len(names)} entries, OK")
PY
echo "bundle: $B.zip ($(du -h "$B.zip" | cut -f1))"
