#!/usr/bin/env bash
set -euo pipefail

# The public image deliberately contains no reusable SSH host private keys.
# Vast's base-image entrypoint sources /etc/vast_boot.d before its injected
# /.launch starts sshd, so generate lease-local keys at the earliest hook.
if command -v ssh-keygen >/dev/null 2>&1 \
  && [[ ! -s /etc/ssh/ssh_host_ed25519_key ]]; then
  ssh-keygen -A
fi
