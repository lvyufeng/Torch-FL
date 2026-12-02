#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
verify_toolchain() {
    printf '%s  %s\n' \
        821af3c74506283c179ca413bb33e6b528805a4dd8a5c09df125e5ad560a9e89 /usr/bin/x86_64-linux-gnu-gcc \
        94df6ff4b32aafdba90e38c0aed70880fe44ee4cf88ecdf411641158f120c1af /usr/bin/python3.10 \
        70b04c40833bdfcdd72b0d3771afe67c74340ff2683b7d26b0dc8e95289263a7 /usr/include/python3.10/Python.h \
        4392c022d8ad3bff42e3b8558b7273befc41d77cb5a20a016074ab912409dbff /usr/include/x86_64-linux-gnu/python3.10/pyconfig.h | sha256sum --check
}

if [[ "${1:-}" == --verify ]]; then
    verify_toolchain
    exit 0
fi

# Match the compiler and Python headers in the Hygon CI image. Use signed
# Jammy snapshots that still contain each of those Ubuntu package revisions.
export DEBIAN_FRONTEND=noninteractive
cat > /tmp/seed-sources.list <<'SOURCES'
deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://snapshot.ubuntu.com/ubuntu/20260315T000000Z/ jammy-updates main
deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://snapshot.ubuntu.com/ubuntu/20260816T134115Z/ jammy main
deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://snapshot.ubuntu.com/ubuntu/20260816T134115Z/ jammy-updates main
deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://snapshot.ubuntu.com/ubuntu/20260901T000000Z/ jammy-updates main
SOURCES
apt_flags=(
    -o Dir::Etc::sourcelist=/tmp/seed-sources.list
    -o Dir::Etc::sourceparts=-
    -o Acquire::Retries=2
    -o Acquire::https::Timeout=16
    -o Acquire::Languages=none
)
pkg_pins=(
    libc6=2.35-0ubuntu3.13 libc-bin=2.35-0ubuntu3.13
    libc6-dev=2.35-0ubuntu3.13 libc-dev-bin=2.35-0ubuntu3.13
    linux-libc-dev=5.15.0-173.183
    gcc-11=11.4.0-1ubuntu1~22.04.3 gcc-11-base=11.4.0-1ubuntu1~22.04.3
    cpp-11=11.4.0-1ubuntu1~22.04.3 libgcc-11-dev=11.4.0-1ubuntu1~22.04.3
    binutils=2.38-4ubuntu2.12 binutils-common=2.38-4ubuntu2.12
    libbinutils=2.38-4ubuntu2.12 binutils-x86-64-linux-gnu=2.38-4ubuntu2.12
    libctf0=2.38-4ubuntu2.12 libctf-nobfd0=2.38-4ubuntu2.12
    python3.10=3.10.12-1~22.04.17 python3.10-minimal=3.10.12-1~22.04.17
    python3.10-dev=3.10.12-1~22.04.17 libpython3.10=3.10.12-1~22.04.17
    libpython3.10-minimal=3.10.12-1~22.04.17 libpython3.10-stdlib=3.10.12-1~22.04.17
    libpython3.10-dev=3.10.12-1~22.04.17 gcc python3-distutils
)
apt-get "${apt_flags[@]}" update
apt-get "${apt_flags[@]}" install -y --no-install-recommends "${pkg_pins[@]}"
apt-get clean
verify_toolchain
