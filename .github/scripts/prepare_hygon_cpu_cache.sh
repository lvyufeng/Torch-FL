#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd "${GITHUB_WORKSPACE:?}"
source .github/version-pins.env

ci_image="$(awk '$1 == "ci_image:" { print $2 }' .github/configs/hygon.yml)"
if [[ "$ci_image" != harbor.baai.ac.cn/flagos-dev/pytorch-plugin-fl:manual-20260816-dcu-ci ||
      "$CPU_TORCH_VERSION_DEFAULT" != 2.10.0 || "$FLAGGEMS_VERSION_DEFAULT" != 5.4.0 ||
      "$FLAGTREE_VERSION_hygon" != 0.7.0+hcu3.6 || "$FLAGTREE_PYTHON_VERSION_dcu" != 3.10 ]]; then
    echo '::warning::No CPU toolchain pin matches the current Hygon CI cohort.'
    exit 1
fi

toolchain=torch-fl-hygon-cpu-toolchain:jammy
archive="$RUNNER_TEMP/hygon-cpu-toolchain.tar.zst"
state="$RUNNER_TEMP/hygon-native-host"
certificates=/etc/ssl/certs/ca-certificates.crt

download() {
    local url="$1" file="$2" checksum="$3"
    curl --fail --silent --show-error --location --retry 3 --retry-all-errors \
        --connect-timeout 10 --max-time 300 --retry-max-time 360 --output "$file" "$url"
    printf '%s  %s\n' "$checksum" "$file" | sha256sum --check
}

prepare_toolchain() {
    local install=/source/.github/scripts/install_hygon_cpu_toolchain.sh
    if [[ -s "$archive" ]] && zstd -dc "$archive" | docker load &&
        docker run --rm --network none --entrypoint /bin/bash \
            --mount "type=bind,source=$GITHUB_WORKSPACE,target=/source,readonly" \
            "$toolchain" "$install" --verify; then
        echo 'Restored the verified Hygon CPU toolchain.'
        return
    fi

    local base=ubuntu-base-22.04.5-base-amd64.tar.gz
    download "https://cdimage.ubuntu.com/ubuntu-base/releases/22.04.5/release/$base" \
        "$RUNNER_TEMP/$base" 242cd8898b33ea806ef5f13b1076ed7c76f9f989d18384452f7166692438ff1a
    docker import "$RUNNER_TEMP/$base" torch-fl-hygon-cpu-toolchain:base
    builder_container="$(docker create --entrypoint /bin/bash \
        --mount "type=bind,source=$GITHUB_WORKSPACE,target=/source,readonly" \
        --mount "type=bind,source=$certificates,target=$certificates,readonly" \
        torch-fl-hygon-cpu-toolchain:base "$install")"
    trap 'docker rm -f "$builder_container" > /dev/null 2>&1 || true' EXIT
    docker start --attach "$builder_container"
    test "$(docker inspect --format '{{.State.ExitCode}}' "$builder_container")" = 0
    docker commit "$builder_container" "$toolchain"
    docker save "$toolchain" | zstd -q -T0 -3 -o "$archive.tmp"
    mv "$archive.tmp" "$archive"
    printf 'toolchain_built=true\n' >> "$GITHUB_OUTPUT"
}

prebuild() {
    local inputs="$RUNNER_TEMP/hygon-cpu-inputs"
    mkdir -p "$inputs" "$state"
    local torch="torch-$CPU_TORCH_VERSION_DEFAULT+cpu-cp310-cp310-manylinux_2_28_x86_64.whl"
    local gems="flag_gems-$FLAGGEMS_VERSION_DEFAULT-py3-none-any.whl"
    local tree="flagtree-$FLAGTREE_VERSION_hygon-cp310-cp310-linux_x86_64.whl"
    local ccache=ccache-4.14.3-linux-x86_64-musl-static.tar.gz
    local pid pids=()
    download "https://download-r2.pytorch.org/whl/cpu/$torch" "$inputs/$torch" \
        a280ffaea7b9c828e0c1b9b3bd502d9b6a649dc9416997b69b84544bd469f215 &
    pids+=("$!")
    download "$FLAGOS_WHEEL_ROOT_DEFAULT/flagos-pypi-hygon/packages/flag-gems/$FLAGGEMS_VERSION_DEFAULT/$gems" "$inputs/$gems" \
        833883a2f005f0f69765cbf00134ac7855ed53d030c5143ea5669bb8717d8fb7 &
    pids+=("$!")
    download "${FLAGTREE_INDEX_URL_DEFAULT%/simple}/packages/flagtree/$FLAGTREE_VERSION_hygon/$tree" "$inputs/$tree" \
        2f1d6f4dbebf805dde92c68a258ed475c83cf46ee412e84890008c6dcced0bcc &
    pids+=("$!")
    download "https://github.com/ccache/ccache/releases/download/v4.14.3/$ccache" "$inputs/$ccache" \
        e4583fd653b794a480b9915358679a75cdd7a7010dd865eaf4cbdc61e665a3f0 &
    pids+=("$!")
    python3 -m pip download --disable-pip-version-check --no-deps --only-binary=:all: \
        --index-url "$PIP_INDEX_URL_DEFAULT" --dest "$inputs" pip==26.2.1
    for pid in "${pids[@]}"; do
        wait "$pid"
    done

    docker run --rm --workdir /source --entrypoint /bin/bash \
        --mount "type=bind,source=$GITHUB_WORKSPACE,target=/source,readonly" \
        --mount "type=bind,source=$inputs,target=/inputs,readonly" \
        --mount "type=bind,source=$state,target=/state" \
        --mount "type=bind,source=$certificates,target=$certificates,readonly" \
        --env GITHUB_WORKSPACE=/source --env RUNNER_TEMP=/tmp --env GITHUB_REPOSITORY \
        --env FLAGOS_ACCELERATOR=hygon --env FLAGOS_BUILD_JOBS=4 --env "TORCH_FL_CI_IMAGE=$ci_image" \
        --env "PIP_INDEX_URL=$PIP_INDEX_URL_DEFAULT" \
        --env PYTHONDONTWRITEBYTECODE=1 --env TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        "$toolchain" -euo pipefail -c '
          export PYTHONPATH=/inputs/pip-26.2.1-py3-none-any.whl
          python3.10 -m pip install --disable-pip-version-check --only-binary=:all: \
            --no-cache-dir --no-deps --no-compile --target /tmp/deps \
            /inputs/torch-*.whl /inputs/flag_gems-*.whl /inputs/flagtree-*.whl \
            setuptools==84.0.0 wheel==0.48.0 packaging==26.3 \
            Cython==3.2.4 PyYAML==6.0.1 SQLAlchemy==2.0.48 greenlet==3.5.6 \
            filelock==3.32.3 fsspec==2026.7.0 Jinja2==3.1.6 MarkupSafe==3.0.3 \
            mpmath==1.3.0 networkx==3.4.2 numpy==1.26.4 sympy==1.14.0 typing_extensions==4.16.0
          export PYTHONPATH=/tmp/deps
          controller=.github/scripts/native_host_ci_cache.py
          if [[ -d /state/previous ]] && python3.10 "$controller" --verify /state/previous; then
            mv -T /state/previous /state/ready
            echo "Reusing the previous verified Hygon compiler snapshot."
          else
            mkdir /state/ready
          fi
          cp /inputs/ccache-*.tar.gz /state/ready/
          time python3.10 "$controller" --prebuild-cpython /state/ready
          python3.10 "$controller" --verify /state/ready
        '
}

case "${1:-}" in
    toolchain) prepare_toolchain ;;
    prebuild) prebuild ;;
    *) echo 'Usage: prepare_hygon_cpu_cache.sh {toolchain|prebuild}' >&2; exit 2 ;;
esac
