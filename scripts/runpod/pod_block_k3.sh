# Block K (sourced by pod_campaign19.sh after block R, 2026-12-10; order of the bubble-driven plan, section 30):
#   K-A  same-pod BF16 single-run reference, COLD reading (this pod is an A100 80GB PCIe; every gate so far used the
#        SXM4 references of 2026-12-08, ~13% faster per prefill chunk). Both verdicts are kept: w03cold (SXM4
#        reference, as before) and w03cold-pcie (same-pod reference); no threshold changes.
#   K-B  the arms (pod_block_k3b.sh), sourced only when K-A is done, so the arms and the source they run can still
#        be synced while the reference runs.
# Uses run / gate / w03 / cpa / _l and OUT, R0, W3 of the campaign.
run ref-single-cold-pcie $OUT/ref-single-cold baseline/ref_bf16_uncapped_cold.yaml single
for r in w03-v122-l1 w03-v122-next-1; do gate $OUT/$r $R0/w03-ref w03cold-pcie $OUT/ref-single-cold; done
gate $OUT/official-next $OUT/ref-single-cold cold-official-pcie
[[ -f scripts/runpod/pod_block_k3b.sh ]] && source scripts/runpod/pod_block_k3b.sh
if [[ -f /root/skip_rest_c19 ]]; then
  _l note c19 - - OK "rest of campaign 19 skipped after block K (/root/skip_rest_c19)"
  echo "$(date +%T) campaign19 done (rest skipped)"
  exit 0
fi
