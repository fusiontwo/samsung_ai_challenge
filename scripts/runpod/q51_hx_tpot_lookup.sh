#!/usr/bin/env bash
# Test whether same-request lookup removes the forward that remains on the short-response tail.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh

RC5=/root/hermes/artifacts/image_overlay/v1.3.5-rc5
REQUEST=en_sum_blank/114/1
INDEPENDENT=en_sum_blank/39/1
FAMILY=en_sum/114/0,en_sum_next/114/0,en_sum_next/114/1,en_sum_next/114/2,en_sum_blank/114/0,$REQUEST
PROBE="streamprobe:ids=$REQUEST,$INDEPENDENT;repeat=2;paced=$FAMILY;with=en_sum/39/0;with_ids=$REQUEST"

aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  [[ ! -e $entry ]] || mv -- "$entry" "$aside/" || exit 3
done
restore_ssh() {
  for entry in "$aside"/*; do [[ ! -e $entry ]] || mv -- "$entry" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh EXIT

pod_within 31 rc5-lookup-clock || exit 0
irun rc5-lookup-clock "$RC5" "$PROBE" --warm --stream-clock \
  --config "$(cfg experiments/a100/exp_v135_short_lookup_one.yaml)"
