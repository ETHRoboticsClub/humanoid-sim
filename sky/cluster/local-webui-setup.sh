#!/usr/bin/env bash
# Deploy the instance and forward its API/viewers to the existing local WebUI.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/connect.py" "$@"
