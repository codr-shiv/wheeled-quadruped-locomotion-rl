#!/usr/bin/env bash
# Full gate for the finalists, F and CTRL (docs/FINE_TUNING_RUNBOOK.md, section 9): CPU only.
#   DC law: audit + speed probe + Terrain 36 seeds x 4 schedules (144 runs)
#   official curve: audit + speed probe + Terrain 12 seeds x 4 schedules (48 runs)
# usage: scripts/rs/rs_finals.sh JOBFILE      JOBFILE lines: NAME CHECKPOINT
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${PY:?set PY to the python of the dhav environment}"
mkdir -p outputs/rs analysis/rs/final
QLOG=outputs/rs/queue.log
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }
mapfile -t JOBS < "$1"
for line in "${JOBS[@]}"; do
  read -r NAME CK _ <<< "$line"
  [[ -z "${NAME:-}" || "$NAME" == \#* ]] && continue
  O="analysis/rs/final/$NAME"
  for spec in "36 dc" "12 xt"; do
    read -r N LAW <<< "$spec"
    if [[ -f "$O/terrain_$LAW.json" ]]; then log "final $NAME $LAW: done before, skipped"; continue; fi
    log "final $NAME: $LAW gate ($N seeds) of $CK"
    scripts/rs/rs_gate.sh "$CK" "$O" "$N" "$LAW" > "$O.$LAW.log" 2>&1 \
      && log "final $NAME $LAW: $(grep -o 'done in [0-9]* min' "$O.$LAW.log")" \
      || log "final $NAME $LAW: FAILED, see $O.$LAW.log"
  done
done
log "finals $1 finished"
