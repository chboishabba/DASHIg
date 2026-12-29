#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runner="${TMPDIR:-/tmp}/dashi_fused_token_credit_runner"
cc -O2 -std=c11 "${root}/phase2_validation/native_fused_token_credit_runner.c" $(pkg-config --cflags --libs wgpu) -o "${runner}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/radeon_icd.json}"
cd "${root}"
exec "${runner}" "$@"
