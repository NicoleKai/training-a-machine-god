#!/usr/bin/env bash
set -euo pipefail

# Reproducible PDF build for:
# "Training a Machine God: AI Alignment with Objective Ontologies in Concept Manifolds as Verifiable Rewards"
# Supports standard Chromium / Google Chrome / Brave as well as NixPak-sandboxed Chromium.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_HTML="${REPO_DIR}/src/manuscript.html"
OUT_PDF="${1:-${REPO_DIR}/Training-a-Machine-God.pdf}"

BROWSER=""
for candidate in chromium chromium-browser google-chrome-stable google-chrome brave; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    BROWSER="${candidate}"
    break
  fi
done

if [[ -z "${BROWSER}" ]]; then
  echo "error: Chromium, Brave, or Google Chrome is required for MathML + CSS @page PDF compilation." >&2
  exit 1
fi

NIXPAK_TMP="/tmp/nixpak-org.chromium.Chromium"
BROWSER_PATH="$(command -v "${BROWSER}")"
if [[ "${BROWSER}" == "chromium" ]] && { [[ -d "${NIXPAK_TMP}" ]] || grep -q "NIXPAK" "${BROWSER_PATH}" 2>/dev/null; }; then
  mkdir -p "${NIXPAK_TMP}"
  PROFILE_DIR="${NIXPAK_TMP}/pdf-profile-$$"
  mkdir -p "${PROFILE_DIR}"
  cp -f "${SRC_HTML}" "${NIXPAK_TMP}/manuscript.html"
  rm -f "${NIXPAK_TMP}/manuscript-build.pdf"
  "${BROWSER}" --headless --disable-gpu --no-pdf-header-footer \
    --user-data-dir="/tmp/pdf-profile-$$" \
    --print-to-pdf="/tmp/manuscript-build.pdf" \
    "file:///tmp/manuscript.html"
  cp -f "${NIXPAK_TMP}/manuscript-build.pdf" "${OUT_PDF}"
  rm -rf "${NIXPAK_TMP}/manuscript-build.pdf" "${NIXPAK_TMP}/manuscript.html" "${PROFILE_DIR}"
else
  PROFILE_DIR="$(mktemp -d /tmp/pdf-profile.XXXXXX)"
  "${BROWSER}" --headless --disable-gpu --no-pdf-header-footer \
    --user-data-dir="${PROFILE_DIR}" \
    --print-to-pdf="${OUT_PDF}" \
    "file://${SRC_HTML}"
  rm -rf "${PROFILE_DIR}"
fi

echo "Built PDF: ${OUT_PDF} ($(wc -c < "${OUT_PDF}") bytes)"

(
  cd "${REPO_DIR}"
  sha256sum \
    Training-a-Machine-God.pdf \
    README.md \
    MANUSCRIPT.md \
    PRIOR_ART_DEDICATION.md \
    LICENSE \
    CITATION.cff \
    src/manuscript.html \
    src/figures/fig1-om-rlvr-loop.svg \
    src/figures/fig2-ontology-hodge-atlas.svg \
    src/figures/fig3-freedom-prosperity-geometry.svg \
    src/figures/fig4-staircasing-vs-hermite-reward.svg \
    > src/SHA256SUMS
)
echo "Updated cryptographic digest ledger: ${REPO_DIR}/src/SHA256SUMS"
