#!/usr/bin/env bash
# Remaining diagnosis allocation: inspect the short-request verification path.
export HERMES_LOOKUP_BUNDLE=v1.3.5-rc4 HERMES_LOOKUP_SCREEN_ONLY=1
exec /root/hermes/scripts/runpod/q44_hx_lookup_capacity.sh
