#!/usr/bin/env bash
set -euo pipefail

HOOK_MODE="manual"
if [ "${1:-}" = "--hook=pre-push" ] || [ "${1:-}" = "--hook=post-merge" ]; then
  HOOK_MODE="${1#--hook=}"
fi

if [ "${OVERLEAF_SYNC:-1}" = "0" ]; then
  exit 0
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
REPORT_DIR="${REPO_ROOT}/report"
AUTH_FILE="${OLSYNC_AUTH_FILE:-${REPO_ROOT}/.olauth}"
PROJECT_NAME="${OLSYNC_PROJECT:-reliability-system_project}"
SERVER_URL="${OLSYNC_SERVER:-https://overleaf.tsinghua.edu.cn}"

if [ ! -d "${REPORT_DIR}" ]; then
  exit 0
fi

if [ ! -f "${AUTH_FILE}" ]; then
  echo "[overleaf-sync] Skipped: ${AUTH_FILE} not found (run 'ols login --server ${SERVER_URL}' to enable)." >&2
  exit 0
fi

if ! command -v ols >/dev/null 2>&1 && [ -x "${HOME}/.pyenv/shims/ols" ]; then
  PATH="${HOME}/.pyenv/shims:${PATH}"
fi

if ! command -v ols >/dev/null 2>&1; then
  echo "[overleaf-sync] Skipped: 'ols' not found in PATH." >&2
  exit 0
fi

TMP_LOG="$(mktemp)"
trap 'rm -f "${TMP_LOG}"' EXIT

echo "[overleaf-sync] Running two-way sync with Overleaf (${PROJECT_NAME})..."
set +e
if (exec </dev/tty) 2>/dev/null; then
  PYTHONUNBUFFERED=1 ols -p "${REPORT_DIR}" -n "${PROJECT_NAME}" --auth-file "${AUTH_FILE}" --server "${SERVER_URL}" </dev/tty 2>&1 | tee "${TMP_LOG}"
  OLS_STATUS=${PIPESTATUS[0]}
else
  PYTHONUNBUFFERED=1 ols -p "${REPORT_DIR}" -n "${PROJECT_NAME}" --auth-file "${AUTH_FILE}" --server "${SERVER_URL}" 2>&1 | tee "${TMP_LOG}"
  OLS_STATUS=${PIPESTATUS[0]}
fi
set -e

if [ "${OLS_STATUS}" -ne 0 ]; then
  echo "[overleaf-sync] Sync failed (exit ${OLS_STATUS}). If your session expired, run 'ols login --server ${SERVER_URL}'." >&2
  if [ "${HOOK_MODE}" = "pre-push" ]; then
    echo "[overleaf-sync] Aborting push so conflicts are not missed. Bypass with 'OVERLEAF_SYNC=0 git push' or 'git push --no-verify'." >&2
    exit 1
  fi
  exit 0
fi

HAS_DOWNLOAD=0
HAS_SKIP=0
grep -q '^\[DOWNLOAD\]' "${TMP_LOG}" && HAS_DOWNLOAD=1
grep -q '^\[SKIP\]' "${TMP_LOG}" && HAS_SKIP=1

if [ "${HAS_DOWNLOAD}" -eq 1 ] || [ "${HAS_SKIP}" -eq 1 ]; then
  echo "" >&2
  if [ "${HAS_SKIP}" -eq 1 ]; then
    echo "[overleaf-sync] Unresolved conflict(s) were skipped between Git and Overleaf." >&2
  fi
  if [ "${HAS_DOWNLOAD}" -eq 1 ]; then
    echo "[overleaf-sync] Newer file(s) were downloaded from Overleaf into report/." >&2
  fi
  if [ "${HOOK_MODE}" = "pre-push" ]; then
    echo "[overleaf-sync] Stopping 'git push' so you can inspect 'git status report/' / 'git diff report/', commit the synced edits, and push again." >&2
    echo "[overleaf-sync] (Bypass once with 'OVERLEAF_SYNC=0 git push' or 'git push --no-verify'.)" >&2
    exit 1
  else
    echo "[overleaf-sync] Review 'git status report/' / 'git diff report/' and commit any Overleaf edits." >&2
  fi
fi
