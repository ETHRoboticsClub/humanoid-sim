#!/usr/bin/env bash
# Physics episodes for one task on this node, WORKERS processes side by side (one SONIC thread each), copied to S3
# every 5 minutes and at the end (a spot node can go at any time).
#   TASK=pick N=400 WORKERS=10 SEED0=100 OUT=~/data/pick S3=s3://.../data/pick bash vla/run_batch.sh [--walk]
set -u
TASK=${TASK:-pick}; N=${N:-400}; WORKERS=${WORKERS:-10}; SEED0=${SEED0:-100}; OUT=${OUT:-$HOME/data/$TASK}
AWS=${AWS:-$HOME/awsv/bin/aws}
per=$(( (N + WORKERS - 1) / WORKERS ))
mkdir -p "$OUT"
pids=()
for w in $(seq 0 $((WORKERS - 1))); do
  ~/venv/bin/python vla/gen_mj.py --task "$TASK" --episodes "$per" --seed $((SEED0 + w)) --out "$OUT/w$w" "$@" \
    > "$OUT/w$w.log" 2>&1 &
  pids+=($!)
done
sync_s3() { [ -n "${S3:-}" ] && "$AWS" s3 sync --only-show-errors "$OUT" "$S3" --exclude "*.mp4"; }
( while sleep 300; do sync_s3; done ) &
SYNCER=$!
wait "${pids[@]}"
kill $SYNCER 2> /dev/null
sync_s3
cat "$OUT"/w*.log | grep -E "^SUMMARY"
