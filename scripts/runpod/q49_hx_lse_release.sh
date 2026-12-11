#!/usr/bin/env bash
# Validate the immutable image containing the A100 segmented-attention merge fix.
export HERMES_FINAL_BUNDLE=v1.3.5-rc5
export HERMES_FINAL_STOP_ON_FAILURE=1
exec bash /root/hermes/scripts/runpod/q42_hx_final.sh
