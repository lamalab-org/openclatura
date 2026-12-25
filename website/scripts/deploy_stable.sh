#!/usr/bin/env bash
# Deploy the public (stable) site to the 'openclatura' Vercel project.
#
#   ./website/scripts/deploy_stable.sh              # version from pyproject.toml
#   ./website/scripts/deploy_stable.sh 0.4.0        # an explicit PyPI version
#
# CI runs this on every push to main that bumps the version (see
# .github/workflows/deploy-website.yml); it also works from a laptop after
# `npx vercel login`.
#
# The site installs openclatura at build time, so the deployment is pinned to
# exactly one version. The pin is taken from the argument or pyproject.toml,
# never from website/requirements.txt (whose openclatura line is replaced).
# If that version is not on PyPI yet the script waits for it, and if it still
# cannot be downloaded after PYPI_WAIT_SECONDS it installs the package from the git
# commit instead (GIT_SHA, default: HEAD) so the release never stalls.
#
# Environment:
#   VERCEL_TOKEN, VERCEL_ORG_ID, VERCEL_PROJECT_ID   non-interactive auth (CI)
#   PYPI_WAIT_SECONDS   how long to wait for PyPI (default 1200; 0 = don't wait)
#   PYTHON_BIN          Python with pip (default python3)
#   DEPLOY_MAX_ATTEMPTS  attempts for release-availability errors (default 3)
#   DEPLOY_RETRY_SECONDS delay between those attempts (default 30)
#   GIT_SHA             commit to install from when PyPI has no such version
set -euo pipefail

REPO_URL="https://github.com/lamalab-org/openclatura"
VERCEL="${VERCEL_BIN:-npx --yes vercel@latest}"

cd "$(dirname "$0")/.."
SITE_DIR="$PWD"
ROOT_DIR="$(cd .. && pwd)"

VERSION="${1:-$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/pyproject.toml")}"
if [[ -z "$VERSION" ]]; then
  echo "error: could not read the version from pyproject.toml" >&2
  exit 1
fi
GIT_SHA="${GIT_SHA:-$(git -C "$ROOT_DIR" rev-parse HEAD)}"
WAIT="${PYPI_WAIT_SECONDS:-1200}"

PYTHON="${PYTHON_BIN:-python3}"
ATTEMPTS="${DEPLOY_MAX_ATTEMPTS:-3}"
RETRY_DELAY="${DEPLOY_RETRY_SECONDS:-30}"
for value in "$WAIT" "$ATTEMPTS" "$RETRY_DELAY"; do
  if [[ ! "$value" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "error: wait and retry settings must be nonnegative integers" >&2
    exit 1
  fi
done
if (( ATTEMPTS < 1 )); then
  echo "error: DEPLOY_MAX_ATTEMPTS must be at least 1" >&2
  exit 1
fi
# Missing pip is a configuration error, not a reason to fall back to git.
"$PYTHON" -m pip --version >/dev/null
STAGE="$(mktemp -d)"
PROBE="$(mktemp -d)"
trap 'rm -rf "$STAGE" "$PROBE"' EXIT

on_pypi() {
  # The JSON release endpoint can be ahead of the package index/CDN. Check
  # the installer path and actually download the wheel, without a local cache.
  "$PYTHON" -m pip --isolated download --disable-pip-version-check \
    --no-cache-dir --no-deps --only-binary=:all: --retries 0 --timeout 10 \
    --index-url https://pypi.org/simple --dest "$PROBE" \
    "openclatura==$VERSION" >"$PROBE/probe.log" 2>&1
}

PIN="openclatura[web]==$VERSION"
deadline=$((SECONDS + WAIT))
until on_pypi; do
  if (( SECONDS >= deadline )); then
    echo "Release wheel unavailable; installing from git commit $GIT_SHA instead."
    cat "$PROBE/probe.log"
    PIN="openclatura[web] @ git+${REPO_URL}@${GIT_SHA}"
    break
  fi
  echo "Waiting for openclatura $VERSION to be downloadable from PyPI…"
  remaining=$((deadline - SECONDS))
  delay=30
  if (( remaining < delay )); then delay=$remaining; fi
  sleep "$delay"
done
echo "Pinning: $PIN"

# Stage exactly what the deployment needs (same layout as deploy_beta.sh).
mkdir -p "$STAGE/api"
cp "$SITE_DIR/vercel.json" "$STAGE/"
cp -r "$SITE_DIR/public" "$STAGE/public"
find "$SITE_DIR/api" -maxdepth 1 -type f ! -name '*.pyc' -exec cp {} "$STAGE/api/" \;
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} +

OTHER_DEPS="$(grep -v -e '^openclatura' -e '^#' -e '^$' "$SITE_DIR/requirements.txt" || true)"
{
  echo "# Staged by scripts/deploy_stable.sh — openclatura $VERSION (commit $GIT_SHA)."
  echo "$PIN"
  if [[ -n "$OTHER_DEPS" ]]; then printf '%s\n' "$OTHER_DEPS"; fi
} > "$STAGE/requirements.txt"

# With VERCEL_ORG_ID/VERCEL_PROJECT_ID in the environment (CI) the CLI needs no
# link; locally, reuse the stable project's link from website/.vercel.
if [[ -z "${VERCEL_PROJECT_ID:-}" && -d "$SITE_DIR/.vercel" ]]; then
  cp -r "$SITE_DIR/.vercel" "$STAGE/.vercel"
fi
echo "Deploying openclatura $VERSION to production…"
for ((attempt=1; attempt<=ATTEMPTS; attempt++)); do
  DEPLOY_ARGS=(deploy --prod --yes --cwd "$STAGE")
  if [[ -n "${VERCEL_TOKEN:-}" ]]; then DEPLOY_ARGS+=(--token "$VERCEL_TOKEN"); fi
  # Retry with a fresh build instead of reusing the failed deployment/cache.
  if (( attempt > 1 )); then DEPLOY_ARGS+=(--force); fi
  if $VERCEL "${DEPLOY_ARGS[@]}" 2>&1 | tee "$PROBE/deploy.log"; then
    exit 0
  else
    status=$?
  fi
  # A remote resolver may still see a stale index even after our download
  # succeeds. Retry only an unavailable exact release, not arbitrary build,
  # authentication, or incompatible-dependency failures.
  if [[ "$PIN" != "openclatura[web]==$VERSION" ]] || \
     ! grep -F -e "no version of openclatura[web]==$VERSION " \
               -e "no version of openclatura==$VERSION " \
               "$PROBE/deploy.log" >/dev/null || (( attempt == ATTEMPTS )); then
    exit "$status"
  fi
  echo "Remote package index has not caught up; retrying in ${RETRY_DELAY}s ($attempt/$ATTEMPTS)."
  sleep "$RETRY_DELAY"
done
