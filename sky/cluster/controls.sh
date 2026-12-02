#!/usr/bin/env bash
# Resolves CONTROLS_DIR to the absolute path of an ETHRC-Humanoid-Controls checkout, or exits 2.
[[ -n "${CONTROLS_DIR:-}" ]] || {
  echo 'Set CONTROLS_DIR to an ETHRC-Humanoid-Controls checkout.' >&2
  exit 2
}
[[ -f "$CONTROLS_DIR/containers/compose.py" && -f "$CONTROLS_DIR/compose.yaml" ]] || {
  echo "CONTROLS_DIR=$CONTROLS_DIR is not an ETHRC-Humanoid-Controls checkout: no containers/compose.py." >&2
  exit 2
}
CONTROLS_DIR="$(cd "$CONTROLS_DIR" && pwd)"
export CONTROLS_DIR
