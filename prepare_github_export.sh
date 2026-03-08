#!/usr/bin/env bash
set -euo pipefail

SRC_ROOT="/Users/fbsh/ane-openpi"
DEST_ROOT="${1:-/Users/fbsh/ane-openpi-export}"
REMOTE_URL="https://github.com/phi-media-lab/ane-openpi.git"

mkdir -p "${DEST_ROOT}"

rsync -a --delete --delete-excluded \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='.DS_Store' \
  --exclude='.vscode/' \
  --exclude='openpi/artifacts/*.mlpackage/' \
  --exclude='openpi/artifacts/*.mlmodelc/' \
  --exclude='openpi/artifacts/**/*.mlpackage/' \
  --exclude='openpi/artifacts/**/*.mlmodelc/' \
  --exclude='openpi/artifacts/*.ts' \
  --exclude='openpi/artifacts/**/*.ts' \
  --exclude='openpi/artifacts/private_api_spike/' \
  --exclude='openpi/artifacts/runtime_compiled/*extract*/' \
  --exclude='openpi/artifacts/runtime_compiled/*.mlmodelc/' \
  --exclude='openpi/third_party/libero/libero/libero/assets/' \
  --exclude='openpi/third_party/aloha/aloha2/workcell_v2/' \
  "${SRC_ROOT}/" "${DEST_ROOT}/"

# Rsync exclude matching on generated artifact paths is not fully reliable
# across all shells/patterns. Enforce removal explicitly in the export tree.
find "${DEST_ROOT}/openpi/artifacts" \
  \( -name '*.ts' -o -name '*.mlpackage' -o -name '*.mlmodelc' \) \
  -prune -exec rm -rf {} + 2>/dev/null || true
rm -rf "${DEST_ROOT}/openpi/artifacts/private_api_spike" 2>/dev/null || true
rm -rf "${DEST_ROOT}/openpi/artifacts/runtime_compiled/"*extract* 2>/dev/null || true

cat > "${DEST_ROOT}/.gitignore" <<'EOF'
.DS_Store
.vscode/
openpi/.venv/
openpi/.pytest_cache/
openpi/__pycache__/
openpi/**/__pycache__/
openpi/artifacts/*.mlpackage/
openpi/artifacts/**/*.mlpackage/
openpi/artifacts/*.mlmodelc/
openpi/artifacts/**/*.mlmodelc/
openpi/artifacts/*.ts
openpi/artifacts/**/*.ts
openpi/artifacts/private_api_spike/
openpi/artifacts/runtime_compiled/*extract*/
openpi/artifacts/runtime_compiled/*.mlmodelc/
EOF

if [ ! -d "${DEST_ROOT}/.git" ]; then
  git -C "${DEST_ROOT}" init -b main >/dev/null
fi

if git -C "${DEST_ROOT}" remote get-url origin >/dev/null 2>&1; then
  git -C "${DEST_ROOT}" remote set-url origin "${REMOTE_URL}"
else
  git -C "${DEST_ROOT}" remote add origin "${REMOTE_URL}"
fi

cat > "${DEST_ROOT}/GITHUB_EXPORT_NOTES.md" <<'EOF'
# GitHub Export Notes

This export is a push-ready snapshot of `/Users/fbsh/ane-openpi`.

What was intentionally excluded:

- nested git metadata
- local virtual environments
- large generated Core ML packages / compiled model directories
- large private-API spike artifacts
- heavy third-party asset payloads not needed to review the ANE/MLX work

What remains:

- top-level reports and plans
- `openpi/src` code changes
- `openpi/scripts` experiment and benchmark scripts
- lightweight result artifacts such as `.json`, `.md`, `.txt`, `.npz`

Remote:

- `origin = https://github.com/phi-media-lab/ane-openpi.git`
EOF

printf 'Prepared export repo at %s\n' "${DEST_ROOT}"
git -C "${DEST_ROOT}" remote -v
git -C "${DEST_ROOT}" status --short --branch
