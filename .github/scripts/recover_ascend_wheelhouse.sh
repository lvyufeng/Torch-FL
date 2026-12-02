#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
source .github/version-pins.env
python3 .github/scripts/prepare_cpu_torch.py recover \
  --directory "${RECOVERY_PATH:?}" --partial-directory "${PARTIAL_PATH:?}" \
  --cohort-sha256 "${COHORT_SHA256:?}" \
  --index-url "$CPU_TORCH_INDEX_URL_DEFAULT" \
  --release-wheel flagtree "$FLAGTREE_VERSION_ascend" "$FLAGTREE_INDEX_URL_DEFAULT" "$FLAGTREE_WHEEL_ascend" "$FLAGTREE_WHEEL_SHA256_ascend" \
  --release-wheel flag-gems "$FLAGGEMS_VERSION_DEFAULT" "$FLAGOS_WHEEL_ROOT_DEFAULT/flagos-pypi-ascend/simple" "$FLAGGEMS_WHEEL_ascend" "$FLAGGEMS_WHEEL_SHA256_ascend" \
  --release-wheel flagcx "$FLAGCX_VERSION_ascend" "$FLAGOS_WHEEL_ROOT_DEFAULT/flagos-pypi-ascend/simple" "$FLAGCX_WHEEL_ascend" "$FLAGCX_WHEEL_SHA256_ascend"
printf 'path=%s\n' "$RECOVERY_PATH" >> "$GITHUB_OUTPUT"
