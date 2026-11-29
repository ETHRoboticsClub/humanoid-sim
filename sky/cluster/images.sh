#!/usr/bin/env bash
# Shared image references for building and running the cloud simulation stack.
export ETHRC_IMAGE=${ETHRC_IMAGE:-ethrc-controls:simulation-gpu}
export ETHRC_TELEOP_IMAGE=${ETHRC_TELEOP_IMAGE:-ethrc-controls:teleop}
export HSIM_IMAGE=${HSIM_IMAGE:-humanoid-sim:local}
export HSIM_KIT_IMAGE=${HSIM_KIT_IMAGE:-humanoid-sim:kit}
export ETHRC_NOVNC_IMAGE=${ETHRC_NOVNC_IMAGE:-ethrc-sim-novnc:local}
