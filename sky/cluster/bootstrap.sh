#!/usr/bin/env bash
# Host prerequisites only; all application dependencies belong to the images.
set -euo pipefail
# Driver installation/reboots belong to the GPU host image, not application setup.
# shellcheck disable=SC1091
source /etc/os-release
[[ "$ID" == ubuntu ]] || {
  echo 'Cloud setup requires Ubuntu.' >&2
  exit 1
}
[[ "$(uname -m)" == x86_64 ]] || {
  echo 'Cloud simulation deployment requires amd64' >&2
  exit 1
}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
packages=(ca-certificates curl gnupg git git-lfs python3 xauth x11-utils xserver-xorg-core)
missing=()
for package in "${packages[@]}"; do
  code=0
  status="$(dpkg-query -W -f='${db:Status-Status}' "$package")" || code=$?
  # dpkg-query exits 1 for a package it does not know: not installed.
  if ((code > 1)); then
    echo "dpkg-query failed with exit $code for $package." >&2
    exit 1
  fi
  if ((code == 1)) || [[ "$status" != installed ]]; then
    missing+=("$package")
  fi
done
if [[ ${#missing[@]} -gt 0 ]]; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends "${missing[@]}"
fi
if ! command -v docker >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends docker.io
fi
if ! sudo docker compose version >/dev/null 2>&1; then
  sudo apt-get update
  if dpkg-query -W docker-ce-cli >/dev/null 2>&1; then
    sudo apt-get install -y --no-install-recommends docker-compose-plugin
  else
    sudo apt-get install -y --no-install-recommends docker-compose-v2
  fi
fi
if ! sudo docker buildx version >/dev/null 2>&1; then
  sudo apt-get update
  if dpkg-query -W docker-ce-cli >/dev/null 2>&1; then
    sudo apt-get install -y --no-install-recommends docker-buildx-plugin
  else
    sudo apt-get install -y --no-install-recommends docker-buildx
  fi
fi
sudo systemctl enable --now docker
sudo docker version
sudo docker compose version
if ! command -v nvidia-ctk >/dev/null; then
  # NVIDIA's production apt repository; host package versions are recorded below.
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
    sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  # https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
  toolkit_version=1.20.1-1
  sudo apt-get install -y --no-install-recommends \
    "nvidia-container-toolkit=$toolkit_version" "nvidia-container-toolkit-base=$toolkit_version" \
    "libnvidia-container-tools=$toolkit_version" "libnvidia-container1=$toolkit_version"
fi
if ! sudo docker info --format '{{json .Runtimes}}' | python3 -c \
  'import json, sys; sys.exit(0 if "nvidia" in json.load(sys.stdin) else 1)'; then
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi
if ! docker info >/dev/null 2>&1; then
  sudo usermod -aG docker "$(id -un)"
  echo 'Docker group access installed; instance-setup.sh activates it for this session.'
fi
mkdir -p "$HOME/ethrc-deployment"
dpkg-query -W -f='${Package}\t${Version}\t${Architecture}\n' \
  >"$HOME/ethrc-deployment/host-packages.tsv"
date -u +%FT%TZ >"$HOME/ethrc-deployment/bootstrap-time.txt"
