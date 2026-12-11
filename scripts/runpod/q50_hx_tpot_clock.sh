#!/usr/bin/env bash
# The same probes and passive clocks on the shipped code, plus uncapped BF16.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh

IO=/root/hermes/artifacts/image_overlay
RC5=$IO/v1.3.5-rc5
RC11=$IO/v1.3.2-rc11
FAIL=en_sum_blank/114/1
OTHER=en_sum_blank/39/1
FAMILY=en_sum/114/0,en_sum_next/114/0,en_sum_next/114/1,en_sum_next/114/2,en_sum_blank/114/0,$FAIL
ARM="streamprobe:ids=$FAIL,$OTHER;repeat=2;paced=$FAMILY;with=en_sum/39/0;with_ids=$FAIL"
COLD="streamprobe:ids=$FAIL,$OTHER;repeat=3"

aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  [[ ! -e $entry ]] || mv -- "$entry" "$aside/" || exit 3
done
restore_ssh() {
  for entry in "$aside"/*; do [[ ! -e $entry ]] || mv -- "$entry" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh EXIT

pod_within 6 rc5-clock || exit 3
irun rc5-clock "$RC5" "$ARM" --stream-clock || exit 3
[[ -s $OUT/rc5-clock/stream_probe.json ]] || exit 4
if ! grep -qE '\[stream-clock\].*"stage":"(core|api|sse)"' "$OUT/rc5-clock/server.log"; then
  _l note rc5-clock - - FAIL "no timestamp events in the server log"
  exit 4
fi
pod_within 17 bf16-clock || exit 3
irun bf16-clock "$RC5" "$COLD" --warm --stream-clock --config "$(cfg baseline/ref_bf16_uncapped_cold.yaml)" || exit 3
pod_within 24 rc11-clock || exit 3
irun rc11-clock "$RC11" "$ARM" --warm --stream-clock || exit 3
pod_within 31 rc5-clock-off || exit 0
irun rc5-clock-off "$RC5" "$ARM" --warm
