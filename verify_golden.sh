#!/usr/bin/env bash
# verify_golden.sh <run-Ordner mit full/> [golden.md5]
# Namenszuordnung: die goldenen Einträge <stem>__FRAME_DONOR.png und
# <stem>__PANEL_ECKTAG.png entsprechen 1:1 <run>/full/<stem>__<METHOD>.png.
# Hinweis: Laeufe mit reinem --game (ohne --methods FRAME_DONOR) schreiben
# DONOR.png (andere Methode, donor.py) statt FRAME_DONOR.png -> FD-Eintraege
# erscheinen als MISSING, das ist Laufparameter, nicht Drift.
set -euo pipefail
RUN=${1:?Benutzung: verify_golden.sh <run-Ordner> [golden.md5]}
GOLDEN=${2:-"$HOME/cleanup_compare/survey/golden_game1.md5"}
ok=0; diff=0; miss=0
while read -r h n; do
  f="$RUN/full/$n"
  if [[ ! -f "$f" ]]; then echo "MISSING  $n"; miss=$((miss+1)); continue; fi
  a=$(md5sum "$f" | cut -d' ' -f1)
  if [[ "$a" == "$h" ]]; then ok=$((ok+1)); else echo "DIFFER   $n (erwartet $h, ist $a)"; diff=$((diff+1)); fi
done < "$GOLDEN"
echo "identisch=$ok abweichend=$diff fehlend=$miss  (golden=$GOLDEN run=$RUN)"