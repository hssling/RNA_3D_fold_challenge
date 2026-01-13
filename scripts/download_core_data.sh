#!/usr/bin/env bash
set -euo pipefail

COMPETITION="${1:-${KAGGLE_COMPETITION:-}}"
OUT_DIR="${2:-data/raw}"

if [[ -z "${COMPETITION}" ]]; then
  echo "Usage: $0 <competition-slug> [output-dir]" >&2
  echo "Or set KAGGLE_COMPETITION in your environment." >&2
  exit 1
fi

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
  echo "Kaggle credentials not found." >&2
  echo "Set KAGGLE_API_TOKEN or set KAGGLE_USERNAME/KAGGLE_KEY, or create ~/.kaggle/kaggle.json." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

FILES=(
  "sample_submission.csv"
  "test_sequences.csv"
  "train_sequences.csv"
  "train_labels.csv"
  "validation_sequences.csv"
  "validation_labels.csv"
  "extra/rna_metadata.csv"
  "PDB_RNA/pdb_release_dates_NA.csv"
)

for file_name in "${FILES[@]}"; do
  out_path="${OUT_DIR}/${file_name}"
  mkdir -p "$(dirname "${out_path}")"
  url_path=$(python3 - <<PY
import urllib.parse
print(urllib.parse.quote("${file_name}", safe=""))
PY
)
  url="https://www.kaggle.com/api/v1/competitions/data/download/${COMPETITION}/${url_path}"
  if command -v curl >/dev/null 2>&1; then
    curl_opts=(-L -o "${out_path}")
    if [[ -s "${out_path}" ]]; then
      curl_opts=(-L -C - -o "${out_path}")
    fi
    if [[ -n "${KAGGLE_TOKEN_VAL}" ]]; then
      curl "${curl_opts[@]}" -H "Authorization: Bearer ${KAGGLE_TOKEN_VAL}" "${url}" || {
        status=$?
        if [[ "${status}" -eq 33 ]]; then
          curl -L -o "${out_path}" -H "Authorization: Bearer ${KAGGLE_TOKEN_VAL}" "${url}"
        else
          exit "${status}"
        fi
      }
    else
      curl "${curl_opts[@]}" -u "${KAGGLE_USER}:${KAGGLE_KEY_VAL}" "${url}" || {
        status=$?
        if [[ "${status}" -eq 33 ]]; then
          curl -L -o "${out_path}" -u "${KAGGLE_USER}:${KAGGLE_KEY_VAL}" "${url}"
        else
          exit "${status}"
        fi
      }
    fi
  elif command -v wget >/dev/null 2>&1; then
    if [[ -n "${KAGGLE_TOKEN_VAL}" ]]; then
      wget -O "${out_path}" --header="Authorization: Bearer ${KAGGLE_TOKEN_VAL}" "${url}"
    else
      wget -O "${out_path}" --user="${KAGGLE_USER}" --password="${KAGGLE_KEY_VAL}" "${url}"
    fi
  else
    echo "curl or wget is required to download data." >&2
    exit 1
  fi
done
