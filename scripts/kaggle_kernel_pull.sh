#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <owner/kernel-name> <output-path>"
  exit 1
fi

KERNEL_SLUG="$1"
OUT_PATH="$2"

mkdir -p "${OUT_PATH}"
kaggle kernels pull "${KERNEL_SLUG}" -p "${OUT_PATH}"
