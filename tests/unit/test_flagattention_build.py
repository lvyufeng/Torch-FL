# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise optional provider discovery without importing a device runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


MODULE = Path(__file__).resolve().parents[2] / "cmake/flagattention.cmake"
CMAKE = shutil.which("cmake")
pytestmark = pytest.mark.skipif(not CMAKE, reason="requires CMake")


def run_config(tmp_path, **settings):
    env = os.environ.copy()
    for key in (
        "FLAGOS_FLAGATTENTION_SOURCE",
        "FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE",
        "FLAGOS_NVIDIA_FA3_SOURCE",
    ):
        env.pop(key, None)
    env.update(settings)
    script = tmp_path / "check.cmake"
    script.write_text(
        f'''cmake_minimum_required(VERSION 3.19)
set(PYTHON_EXECUTABLE "{sys.executable}")
include("{MODULE.as_posix()}")
torch_fl_add_flagattention(consumer)
'''
    )
    return subprocess.run(
        [CMAKE, "-P", str(script)], capture_output=True, text=True, env=env
    )


def test_disabled_or_incomplete_provider(tmp_path):
    settings = {"FLAGOS_FLAGATTENTION_SOURCE": str(tmp_path)}
    assert run_config(tmp_path, **settings).returncode == 0
    result = run_config(tmp_path, **settings, FLAGOS_NVIDIA_FA3_SOURCE="upstream")
    assert result.returncode != 0
    assert "Install FlagAttention" in result.stderr


@pytest.mark.parametrize("checkout", [True, False])
def test_provider_is_discovered_without_import(tmp_path, checkout):
    package = tmp_path / "src/flag_attn"
    provider = package / "native_host"
    provider.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('unexpected import')")
    (provider / "nvidia_fa3.cmake").write_text(
        """function(flag_attn_add_fa3 target source host)
  if(NOT EXISTS "${host}/flagos.h")
    message(FATAL_ERROR "missing stream API")
  endif()
  message(STATUS "selected ${target} ${source}")
endfunction()
"""
    )
    settings = {"PYTHONPATH": str(package.parent)}
    if checkout:
        settings = {"FLAGOS_FLAGATTENTION_SOURCE": str(tmp_path)}
    result = run_config(tmp_path, **settings, FLAGOS_NVIDIA_FA3_SOURCE="upstream")
    assert result.returncode == 0, result.stderr
    assert "selected consumer upstream" in result.stdout
