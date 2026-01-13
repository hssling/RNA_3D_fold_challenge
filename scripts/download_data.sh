#!/usr/bin/env bash
set -euo pipefail

COMPETITION="${1:-${KAGGLE_COMPETITION:-}}"
OUT_DIR="${2:-data/raw}"

if [[ -z "${COMPETITION}" ]]; then
  echo "Usage: $0 <competition-slug> [output-dir]" >&2
  echo "Or set KAGGLE_COMPETITION in your environment." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

if command -v kaggle >/dev/null 2>&1; then
  kaggle competitions download -c "${COMPETITION}" -p "${OUT_DIR}"
else
  KAGGLE_USER="${KAGGLE_USERNAME:-}"
  KAGGLE_KEY_VAL="${KAGGLE_KEY:-}"
  KAGGLE_TOKEN_VAL="${KAGGLE_API_TOKEN:-}"

  if [[ -z "${KAGGLE_USER}" || -z "${KAGGLE_KEY_VAL}" || -z "${KAGGLE_TOKEN_VAL}" ]]; then
    if [[ -f "${HOME}/.kaggle/kaggle.json" ]]; then
      read -r FILE_USER FILE_KEY FILE_TOKEN < <(
        python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path.home().joinpath(".kaggle", "kaggle.json").read_text())
print(data.get("username", ""), data.get("key", ""), data.get("token", "") or data.get("api_token", ""))
PY
      )
      if [[ -z "${KAGGLE_USER}" && -n "${FILE_USER}" ]]; then
        KAGGLE_USER="${FILE_USER}"
      fi
      if [[ -z "${KAGGLE_KEY_VAL}" && -n "${FILE_KEY}" ]]; then
        KAGGLE_KEY_VAL="${FILE_KEY}"
      fi
      if [[ -z "${KAGGLE_TOKEN_VAL}" && -n "${FILE_TOKEN}" ]]; then
        KAGGLE_TOKEN_VAL="${FILE_TOKEN}"
      fi
    fi
  fi

  if [[ -z "${KAGGLE_TOKEN_VAL}" && ( -z "${KAGGLE_USER}" || -z "${KAGGLE_KEY_VAL}" ) ]]; then
    echo "Kaggle CLI not found and no API credentials available." >&2
    echo "Set KAGGLE_API_TOKEN or set KAGGLE_USERNAME/KAGGLE_KEY, or create ~/.kaggle/kaggle.json." >&2
    exit 1
  fi

  ZIP_PATH="${OUT_DIR}/${COMPETITION}.zip"
  if command -v curl >/dev/null 2>&1; then
    if [[ -n "${KAGGLE_TOKEN_VAL}" ]]; then
      curl -L -o "${ZIP_PATH}" -H "Authorization: Bearer ${KAGGLE_TOKEN_VAL}" \
        "https://www.kaggle.com/api/v1/competitions/data/download-all/${COMPETITION}"
    else
      curl -L -o "${ZIP_PATH}" -u "${KAGGLE_USER}:${KAGGLE_KEY_VAL}" \
        "https://www.kaggle.com/api/v1/competitions/data/download-all/${COMPETITION}"
    fi
  elif command -v wget >/dev/null 2>&1; then
    if [[ -n "${KAGGLE_TOKEN_VAL}" ]]; then
      wget -O "${ZIP_PATH}" --header="Authorization: Bearer ${KAGGLE_TOKEN_VAL}" \
        "https://www.kaggle.com/api/v1/competitions/data/download-all/${COMPETITION}"
    else
      wget -O "${ZIP_PATH}" --user="${KAGGLE_USER}" --password="${KAGGLE_KEY_VAL}" \
        "https://www.kaggle.com/api/v1/competitions/data/download-all/${COMPETITION}"
    fi
  else
    echo "curl or wget is required to download data." >&2
    exit 1
  fi
fi

shopt -s nullglob
for zip_file in "${OUT_DIR}"/*.zip; do
  if command -v unzip >/dev/null 2>&1; then
    unzip -n "${zip_file}" -d "${OUT_DIR}"
  else
    python3 - <<PY
import zipfile
from pathlib import Path

zip_path = Path("${zip_file}")
out_dir = Path("${OUT_DIR}")
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(out_dir)
PY
  fi
done
