#!/usr/bin/env bash
# Check the local image incorporating the end-to-end prompt lookup improvement.
export HERMES_FINAL_BUNDLE=v1.3.5-rc6 HERMES_FINAL_STOP_ON_FAILURE=1
exec bash /root/hermes/scripts/runpod/q42_hx_final.sh
