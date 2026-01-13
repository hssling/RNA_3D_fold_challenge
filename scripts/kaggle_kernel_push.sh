#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <kernel-path>"
  exit 1
fi

KERNEL_PATH="$1"

kaggle kernels push -p "${KERNEL_PATH}"
