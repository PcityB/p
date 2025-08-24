#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
RELEASE_DIR="${ROOT_DIR}/release_staging"
ARCHIVE_NAME="intraday-pattern-miner-full-ga-wf_$(date -u +%Y%m%d_%H%M%SZ).zip"

echo "[1/6] Cleaning staging dir..."
rm -rf "${RELEASE_DIR}"
mkdir -p "${RELEASE_DIR}"

echo "[2/6] Copying project files..."
rsync -a \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '.mypy_cache' \
  --exclude '.pytest_cache' \
  --exclude 'release_staging' \
  --exclude 'venv' \
  --exclude '.venv' \
  --exclude '.DS_Store' \
  "${ROOT_DIR}/" "${RELEASE_DIR}/"

echo "[3/6] Verifying required files exist..."
REQ_FILES=(
  "src/template_grid_algorithm.py"
  "src/walkforward.py"
  "src/checkpoint_pipeline.py"
  "app/fastapi_backend.py"
  "app/database_models.py"
  "docker-compose.yml"
  "Dockerfile"
  "pyproject.toml"
)
for f in "${REQ_FILES[@]}"; do
  if [[ ! -f "${RELEASE_DIR}/${f}" ]]; then
    echo "Missing ${f} in staging; aborting."
    exit 1
  fi
done

echo "[4/6] Optional: formatting check (skipped if black is not installed)..."
if command -v black >/dev/null 2>&1; then
  black -q "${RELEASE_DIR}/src" "${RELEASE_DIR}/app" || true
fi

echo "[5/6] Creating archive ${ARCHIVE_NAME}..."
cd "${RELEASE_DIR}/.."
zip -qr "${ARCHIVE_NAME}" "$(basename "${RELEASE_DIR}")"

echo "[6/6] Done."
echo "Archive path: ${RELEASE_DIR}/../${ARCHIVE_NAME}"
