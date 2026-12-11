#!/usr/bin/env bash
# Only the bounded short-output screen can authorize this image's final campaign.
export HERMES_FINAL_BUNDLE=v1.3.5-rc4 HERMES_FINAL_STOP_ON_FAILURE=1
exec /root/hermes/scripts/runpod/q42_hx_final.sh
