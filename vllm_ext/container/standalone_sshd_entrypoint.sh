#!/usr/bin/env bash
set -euo pipefail

# Args/entrypoint-mode Vast leases run the image unchanged and therefore avoid
# Vast's network-dependent SSH image conversion.  Pass the caller's public key
# as base64 so the value remains a single shell token in Vast's --env parser.
: "${MOEVING_SSH_PUBLIC_KEY_B64:?missing MOEVING_SSH_PUBLIC_KEY_B64}"

install -d -m 0700 /root/.ssh
install -d -m 0755 /run/sshd /workspace

key_tmp="$(mktemp)"
trap 'rm -f "${key_tmp}"' EXIT
printf '%s' "${MOEVING_SSH_PUBLIC_KEY_B64}" | base64 --decode >"${key_tmp}"
printf '\n' >>"${key_tmp}"
install -m 0600 "${key_tmp}" /root/.ssh/authorized_keys

# The public image deliberately carries no reusable host private key.
ssh-keygen -A
/usr/sbin/sshd -t

exec /usr/sbin/sshd -D -e \
  -o PermitRootLogin=prohibit-password \
  -o PasswordAuthentication=no \
  -o KbdInteractiveAuthentication=no \
  -o PubkeyAuthentication=yes \
  -o AuthorizedKeysFile=.ssh/authorized_keys \
  -o UsePAM=no
