#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd "${GITHUB_WORKSPACE:?}"
source .github/version-pins.env

state="${RUNNER_TEMP:?}/iluvatar-native-host"
mkdir -p "$state/inputs" "$state/rootfs" "$state/wheels"
python3 .github/scripts/verify_iluvatar_toolchain_inputs.py "$state/inputs" &
toolchain_pid=$!

download() {
  local url="$1" path="$2" checksum="$3"
  curl --fail --silent --show-error --location --retry 2 --connect-timeout 10 --max-time 280 \
    "$url" --output "$path"
  printf '%s  %s\n' "$checksum" "$path" | sha256sum --check
}

torch="torch-$CPU_TORCH_VERSION_DEFAULT+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"
gems="flag_gems-$FLAGGEMS_VERSION_DEFAULT-py3-none-any.whl"
tree="flagtree-$FLAGTREE_VERSION_iluvatar-cp312-cp312-linux_x86_64.whl"
download "https://download-r2.pytorch.org/whl/cpu/$torch" "$state/wheels/$torch" \
  ee40b8a4b4b2cf0670c6fd4f35a7ef23871af956fecb238fbf5da15a72650b1d &
torch_pid=$!
download "$FLAGOS_WHEEL_ROOT_DEFAULT/flagos-pypi-iluvatar/packages/flag-gems/$FLAGGEMS_VERSION_DEFAULT/$gems" "$state/wheels/$gems" \
  833883a2f005f0f69765cbf00134ac7855ed53d030c5143ea5669bb8717d8fb7 &
gems_pid=$!
download "${FLAGTREE_INDEX_URL_DEFAULT%/simple}/packages/flagtree/$FLAGTREE_VERSION_iluvatar/$tree" "$state/wheels/$tree" \
  af6a7c9eddf167441fd872c3e6d673e9da572608dee79dba655b0775db740176 &
tree_pid=$!
# The published FlagTree library links libnccl when importing its optional
# communication module. Satisfy that import in the CPU-only experiment.
nccl=nvidia_nccl_cu12-2.27.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
download "https://files.pythonhosted.org/packages/6e/89/f7a07dc961b60645dbbf42e80f2bc85ade7feb9a491b11a1e973aa00071f/$nccl" "$state/wheels/$nccl" \
  ad730cf15cb5d25fe849c6e6ca9eb5b76db16a80f13f425ac68d8e2e55624457 &
nccl_pid=$!
cudart=cuda-cudart-10-2_10.2.89-1_amd64.deb
download "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/$cudart" "$state/inputs/$cudart" \
  c958ac2786d35b6ccaa164b8a3e82f95483a281b0bfd205e39aafd06d28aec82 &
cudart_pid=$!
driver=cuda-driver-dev-10-2_10.2.89-1_amd64.deb
download "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/$driver" "$state/inputs/$driver" \
  282c90c8f0b0aa1f47d41087ba8f64b0192ce1d53df8a187bf7a43d5f3c55d1a &
driver_pid=$!
archive=ccache-4.14.3-linux-x86_64-musl-static.tar.gz
download "https://github.com/ccache/ccache/releases/download/v4.14.3/$archive" "$state/inputs/$archive" \
  e4583fd653b794a480b9915358679a75cdd7a7010dd865eaf4cbdc61e665a3f0 &
ccache_pid=$!
wait "$toolchain_pid"

for layer in "$state"/inputs/layer-*.tar.gz; do
  sudo tar -xzf "$layer" --numeric-owner --exclude='.wh.*' --exclude='*/.wh.*' -C "$state/rootfs"
done
sudo tar --numeric-owner -C "$state/rootfs" -cf - . | docker import --platform linux/amd64 - iluvatar-native-host:cpu
for pid in "$torch_pid" "$gems_pid" "$tree_pid" "$ccache_pid" "$nccl_pid" "$cudart_pid" "$driver_pid"; do wait "$pid"; done
dpkg-deb --extract "$state/inputs/$cudart" "$state/runtime"
dpkg-deb --extract "$state/inputs/$driver" "$state/runtime"
runtime_lib="$state/runtime/usr/local/cuda-10.2/targets/x86_64-linux/lib"
test -s "$runtime_lib/stubs/libcuda.so"
ln -s stubs/libcuda.so "$runtime_lib/libcuda.so.1"

image="$(awk '$1 == "ci_image:" {print $2}' .github/configs/iluvatar.yml)"
docker run --rm -i \
  --mount "type=bind,source=$GITHUB_WORKSPACE,target=/workspace,readonly" \
  --mount "type=bind,source=$state,target=/state" \
  --workdir /workspace --env GITHUB_WORKSPACE=/workspace --env RUNNER_TEMP=/state \
  --env GITHUB_REPOSITORY --env "TORCH_FL_CI_IMAGE=$image" \
  --env "PIP_INDEX_URL=$PIP_INDEX_URL_DEFAULT" --env "CCACHE_ARCHIVE=$archive" \
  --env LD_LIBRARY_PATH=/usr/local/lib \
  iluvatar-native-host:cpu /bin/bash -s <<'BASH'
set -euo pipefail
test "$(gcc -dumpfullversion)" = 13.3.0
sha256sum "$(command -v gcc)" "$(gcc -print-prog-name=cc1)"
/usr/local/bin/python3.12 -m venv /state/venv
export PATH="/state/venv/bin:$PATH"
python -c 'import sys; assert sys.version_info[:3] == (3, 12, 11)'
python -m pip install --only-binary=:all: --no-cache-dir --no-deps --no-compile \
  /state/wheels/*.whl setuptools==84.2.1 packaging==26.4 Cython==3.2.4 \
  pybind11 PyYAML==6.0.1 SQLAlchemy==2.0.48 greenlet==3.5.6 numpy==1.26.4 \
  filelock==4.2.4 fsspec==2026.9.0 typing_extensions==4.16.0 Jinja2==3.1.6 \
  MarkupSafe==3.0.3 mpmath==1.3.0 networkx==3.7 sympy==1.14.0
export LD_LIBRARY_PATH="/state/venv/lib/python3.12/site-packages/nvidia/nccl/lib:/state/runtime/usr/local/cuda-10.2/targets/x86_64-linux/lib:$LD_LIBRARY_PATH"
export FLAGOS_ACCELERATOR=iluvatar
controller=.github/scripts/native_host_ci_cache.py
if [[ -d /state/previous ]]; then
  python "$controller" --verify /state/previous
  mv -T /state/previous /state/ready
else
  mkdir /state/ready
fi
cp "/state/inputs/$CCACHE_ARCHIVE" /state/ready/
time python "$controller" --prebuild-cpython /state/ready
python "$controller" --verify /state/ready
BASH
