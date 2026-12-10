#!/usr/bin/env bash
# The station end to end, in humanoid-sim's Kit image (docker/Dockerfile.kit) from the repo root: the G1 asset with
# driven hands, the saved scene (build_station.py), N picks each in a fresh process from the saved scene (the reopen
# test), one rendered pick (head cameras, observers), and the summary.
#   HANGAR=/data/hangar N=5 OUT=outputs/real2sim bash real2sim/sim/run_station.sh
# STAGES picks a subset: "asset station picks render summary" (default), and "layers", composite.py's input. OBJECT (a
# prop.json, object_usd.py) and GRIP (JSON of Grip's fields) put a fitted object on the table instead of the can. ROOM, a
# folder with a phone_room.py room.json and its splat.ply, is picked in instead of the hangar (room_station.py), the
# robot facing HEADING_DEG with the object REACH (ahead, left; m) of its pelvis.
set -uo pipefail
HANGAR=${HANGAR:-/data/hangar}
OUT=${OUT:-outputs/real2sim}
N=${N:-5}
STAGES=${STAGES:-"asset station picks render summary"}
mkdir -p "$OUT/picks"
failed=0
has() { [[ " $STAGES " == *" $1 "* ]]; }
if has asset; then
  humanoid-sim --robot g1_29dof_with_hand_rev_1_0 build-asset | tail -1 || exit 1
fi
if has station && [ -n "${ROOM:-}" ]; then
  python real2sim/sim/room_station.py --room "$ROOM/room.json" --splat "$ROOM/splat.ply" --object "$OBJECT" \
    --out "$OUT/station" --heading-deg "${HEADING_DEG:-0}" --reach="${REACH:-0.42,-0.12}" \
    ${GRIP:+--grip "$GRIP"} > "$OUT/station.log" 2>&1 \
    || { echo "room_station failed:"; tail -30 "$OUT/station.log"; exit 1; }
  tail -60 "$OUT/station.log"
elif has station; then
  python real2sim/sim/build_station.py --hangar "$HANGAR" --out "$OUT/station" ${OBJECT:+--object "$OBJECT"} \
    ${GRIP:+--grip "$GRIP"} > "$OUT/station.log" 2>&1 \
    || { echo "build_station failed:"; tail -30 "$OUT/station.log"; exit 1; }
  tail -40 "$OUT/station.log"
fi
if has picks; then
  for i in $(seq 0 $((N - 1))); do
    python real2sim/sim/pick.py --scene "$OUT/station/station.json" --out "$OUT/picks/run_$i" \
      > "$OUT/picks/run_$i.log" 2>&1 || { echo "run_$i failed:"; tail -30 "$OUT/picks/run_$i.log"; failed=1; break; }
    tail -1 "$OUT/picks/run_$i.log"
  done
fi
if has render && [ $failed = 0 ]; then
  python real2sim/sim/pick.py --scene "$OUT/station/station.json" --out "$OUT/picks/render" --render \
    > "$OUT/picks/render.log" 2>&1 || { echo "render failed:"; tail -40 "$OUT/picks/render.log"; failed=1; }
  tail -1 "$OUT/picks/render.log"
fi
if has layers && [ $failed = 0 ]; then
  rm -rf "$OUT/layers"
  for when in rest held; do
    python real2sim/sim/pick.py --scene "$OUT/station/station.json" --out "$OUT/layers" --layers "$when" \
      > "$OUT/layers_$when.log" 2>&1 || { echo "layers failed:"; tail -40 "$OUT/layers_$when.log"; failed=1; }
  done
fi
if has summary; then
  python real2sim/sim/summarize.py "$OUT/picks" > "$OUT/summary.json" && cat "$OUT/summary.json" || failed=1
fi
exit $failed
