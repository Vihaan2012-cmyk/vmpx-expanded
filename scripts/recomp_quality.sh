#!/usr/bin/env bash
# Recompile-quality scorecard (lever #1): emit a whole-image --emit-direct
# recompile of a PE, compile it, and report the "chances/quality of recomp"
# metrics -- compile pass/fail with a ranked error histogram, the unhandled
# x86 mnemonics that cost faithfulness, boundary-stub count, and the emit stats.
#
# usage: scripts/recomp_quality.sh <pe> [out_dir] [closure_rva]
#   no closure_rva  -> whole-image emit (every exception-table function)
#   closure_rva hex -> bounded call-closure from that seed (faster)
set -u
PE="${1:?usage: recomp_quality.sh <pe> [out_dir] [closure_rva]}"
OUT="${2:-$(dirname "$PE")/recomp_quality}"
SEED="${3:-}"
VMPX="${VMPX:-./target/release/vmpx.exe}"
mkdir -p "$OUT"
CFILE="$OUT/recomp.c"; ERR="$OUT/emit.err"; CERR="$OUT/compile.err"

echo "== emit =="
if [ -n "$SEED" ]; then
  "$VMPX" decompile "$PE" --native --emit-direct --rva "$SEED" --closure-limit "${CLOSURE:-600}" >"$CFILE" 2>"$ERR"
else
  "$VMPX" decompile "$PE" --native --emit-direct >"$CFILE" 2>"$ERR"
fi
LINES=$(wc -l <"$CFILE")
echo "emitted: $LINES lines -> $CFILE"

echo "== emit stats =="
grep -oE 'functions=[0-9]+ boundary_stubs=[0-9]+ call_sites=[0-9]+ imports_bound=[0-9]+ data_objects=[0-9]+' "$ERR" | tail -1
echo "-- unhandled mnemonics (faithfulness cost) --"
grep -oE 'unhandled=[^ ]+' "$ERR" | tail -1 | sed 's/unhandled=//' | tr ',' '\n' | sort | uniq -c | sort -rn | head -20

echo "== compile (g++ -std=c++17 -O1 -mcmodel=large -c) =="
if g++ -std=c++17 -O1 -mcmodel=large -c "$CFILE" -o "$OUT/recomp.o" 2>"$CERR"; then
  echo "COMPILE OK  ($(ls -la "$OUT/recomp.o" | awk '{print $5}') bytes)"
else
  echo "COMPILE FAILED -- top error causes:"
  # normalize errors (strip file:line and identifiers) to cluster causes
  grep -oE 'error:.*' "$CERR" \
    | sed -E 's/[0-9]+/N/g; s/\x27[^\x27]*\x27/X/g' \
    | sort | uniq -c | sort -rn | head -15
  echo "(total errors: $(grep -c 'error:' "$CERR"))"
fi
