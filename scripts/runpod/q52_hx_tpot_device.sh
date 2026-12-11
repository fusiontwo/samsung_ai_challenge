#!/usr/bin/env bash
# Divide forward/sampling device work from the existing CPU output-copy wait.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh

RC5=/root/hermes/artifacts/image_overlay/v1.3.5-rc5
REQUESTS=en_sum_blank/114/1,en_sum_blank/39/1
aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  [[ ! -e $entry ]] || mv -- "$entry" "$aside/" || exit 3
done
restore_ssh() {
  for entry in "$aside"/*; do [[ ! -e $entry ]] || mv -- "$entry" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh EXIT

pod_within 32 rc5-device-clock || exit 0
irun rc5-device-clock "$RC5" "streamprobe:ids=$REQUESTS;repeat=2" --warm --stream-gpu-clock || exit 3
pod_within 35 bf16-device-clock || exit 0
irun bf16-device-clock "$RC5" "streamprobe:ids=$REQUESTS;repeat=2" --warm --stream-gpu-clock \
  --config "$(cfg baseline/ref_bf16_uncapped_cold.yaml)"
