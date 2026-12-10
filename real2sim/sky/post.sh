#!/usr/bin/env bash
# After a station job, on the node's host: the rendered pick's frames as MP4s, then the station, the runs and the
# videos to S3 under $ARTIFACTS/$RUN_ID (default: the UTC time), and presigned links (2 days) to what a person looks at.
set -uo pipefail
OUT=${OUT:-$HOME/outputs/real2sim}
RUN_ID=${RUN_ID:-$(date -u +%Y-%m-%d-%H%M)}
ARTIFACTS=${ARTIFACTS:-s3://ethrc-g1-sim-artifacts-e7b63a50/runs/real2sim-pick}
AWS=${AWS:-$HOME/awsv/bin/aws}
R="$OUT/picks/render"
FPS=$(python3 -c "import json; print(json.load(open('$R/result.json'))['render']['fps'])" 2>/dev/null || echo 15)
if [ -d "$R/frames" ]; then
  mkdir -p "$OUT/videos" || exit 1
  for s in "$R"/frames/*/; do
    name=$(basename "$s")
    ffmpeg -y -loglevel error -framerate "$FPS" -i "$s/%05d.jpg" -c:v libx264 -pix_fmt yuv420p -crf 23 \
      -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" "$OUT/videos/pick_$name.mp4" || exit 1
  done
  # Side by side: the front observer and the head D435, both 540 px high.
  if [ -f "$OUT/videos/pick_observer_front.mp4" ] && [ -f "$OUT/videos/pick_sim-d435_rgb.mp4" ]; then
    ffmpeg -y -loglevel error -i "$OUT/videos/pick_observer_front.mp4" -i "$OUT/videos/pick_sim-d435_rgb.mp4" \
      -filter_complex "[1:v]scale=-2:540[d];[0:v][d]hstack=inputs=2" -c:v libx264 -pix_fmt yuv420p -crf 23 \
      "$OUT/videos/pick_side_by_side.mp4"
  fi
  ls -la "$OUT/videos"
fi
DEST="$ARTIFACTS/$RUN_ID"
"$AWS" s3 sync --only-show-errors "$OUT" "$DEST" --exclude "*/frames/*" || exit 1
echo "uploaded to $DEST"
for f in "$OUT"/videos/*.mp4 "$R"/still_*.png "$OUT/summary.json"; do
  [ -f "$f" ] || continue
  rel=${f#"$OUT"/}
  echo "LINK $rel $("$AWS" s3 presign "$DEST/$rel" --expires-in 172800)"
done
