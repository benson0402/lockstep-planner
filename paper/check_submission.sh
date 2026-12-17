#!/usr/bin/env bash
# Camera-ready gate for paper/ppopp (course deadline 12/18).
#
#   bash paper/check_submission.sh     # after ./build.sh; needs latexmk and poppler-utils
#
# Checks, in order: CPU tests; paper/numbers.tex and paper/openreview.txt are up to date; the paper builds in a
# scratch copy (no undefined references or citations; overfull boxes are warnings) and is copied to build/paper.pdf; the body ends by page 10
# (the Workload Distribution section starts right after the Conclusion); camera-ready front matter (authors, no
# \todo text, Workload Distribution present); every font is embedded. Exits non-zero if any hard check fails.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-.venv/bin/python}
fail=0
ok() { printf '  \033[32mok\033[0m  %s\n' "$1"; }
bad() { printf '  \033[31mFAIL\033[0m %s\n' "$1"; fail=1; }
warn() { printf '  \033[33mwarn\033[0m %s\n' "$1"; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "1. CPU tests and generated files"
if "$PY" -m pytest -q -p no:cacheprovider tests >"$TMP/pytest.out" 2>&1; then ok "pytest: $(tail -1 "$TMP/pytest.out")"
else bad "pytest failed:"; tail -20 "$TMP/pytest.out"; fi
"$PY" experiments/paper_numbers.py --check --strict >/dev/null 2>&1 && ok "paper/numbers.tex matches outputs/" || bad "paper/numbers.tex is stale: run $PY experiments/paper_numbers.py"
"$PY" experiments/paper_abstract.py --check >/dev/null 2>&1 && ok "paper/openreview.txt matches the abstract" || bad "paper/openreview.txt is stale: run $PY experiments/paper_abstract.py"

echo "2. Build in a scratch copy"
for tool in latexmk pdftotext pdfinfo pdffonts; do
  command -v $tool >/dev/null || { bad "$tool not found (install TeX Live and poppler-utils)"; exit 1; }
done
cp -r paper "$TMP/"
P="$TMP/paper/ppopp/main.pdf"
if (cd "$TMP/paper/ppopp" && latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex >build.out 2>&1); then
  log="$TMP/paper/ppopp/main.log"
  und=$(grep -cE "(Reference|Citation).*undefined" "$log")
  ovf=$(grep -c "Overfull" "$log")
  [ "$und" = 0 ] && ok "builds, no undefined references" || bad "$und undefined references/citations"
  [ "$ovf" = 0 ] || warn "$ovf overfull boxes (see main.log)"
  cp "$P" "$ROOT/build/paper.pdf" 2>/dev/null || { mkdir -p "$ROOT/build" && cp "$P" "$ROOT/build/paper.pdf"; }
  ok "wrote build/paper.pdf (not tracked; it carries the student IDs and e-mails)"
else
  bad "does not build:"; tail -20 "$TMP/paper/ppopp/build.out"
fi

echo "3. Page limit"
if [ -f "$P" ]; then
  marker=References
  pdftotext "$P" - | grep -qx "Workload Distribution" && marker="Workload Distribution"
  refp=""; n=$(pdfinfo "$P" | awk '/^Pages/{print $2}')
  for p in $(seq 1 "$n"); do pdftotext -f "$p" -l "$p" "$P" - | grep -qx "$marker" && { refp=$p; break; }; done
  # The body may fill page 10. The next heading may then open page 11, but nothing of the body may spill onto it.
  if [ -z "$refp" ]; then bad "no '$marker' heading found"
  elif [ "$refp" -le 10 ]; then ok "body ends on page $refp (limit 10); $n pages in total"
  elif [ "$refp" = 11 ]; then
    first=$(pdftotext -f 11 -l 11 "$P" - | grep -vE '^[[:space:]]*$|^[0-9]{1,4}$|Lockstep: Coupled|NTU-PP-MiniConf' | head -1)
    [ "$first" = "$marker" ] && ok "body ends on page 10 (limit 10); $n pages in total" || bad "body spills onto page 11: '$first'"
  else bad "body runs to page $refp (limit 10)"; fi
fi

echo "4. Camera-ready front matter and fonts"
if [ -f "$P" ]; then
  [ -f paper/ppopp/authors.local.tex ] && ok "student IDs and e-mails from paper/ppopp/authors.local.tex" || bad "paper/ppopp/authors.local.tex missing (copy authors.local.tex.example)"
  grep -Fxq '\submissionfalse' paper/ppopp/main.tex && ok "camera-ready mode set (\\submissionfalse)" || bad "set \\submissionfalse in paper/ppopp/main.tex"
  pdftotext -f 1 -l 1 "$P" - | grep -q "Anonymous Author" && bad "author block still anonymous" || ok "authors listed"
  pdftotext "$P" - | grep -q "TODO" && bad "\\todo text left in the PDF" || ok "no TODO text"
  pdftotext "$P" - | grep -qx "Workload Distribution" && ok "Workload Distribution section present" || bad "Workload Distribution section missing"
  notemb=$(pdffonts "$P" | awk 'NR>2 && $(NF-4)!="yes" {n++} END {print n+0}')
  [ "$notemb" = 0 ] && ok "all fonts embedded" || bad "$notemb fonts not embedded"
fi

echo
[ $fail = 0 ] && echo "All checks passed." || echo "Some checks FAILED."
exit $fail
