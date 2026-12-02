# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Populate the CPU compiler cache for the default Hygon Native Host build."""

import os
from pathlib import Path
import sys
import sysconfig
from types import ModuleType


def prepare_source_package(source):
    """Import the build helpers without starting the installed wheel runtime."""
    if "torch_fl" in sys.modules:
        raise RuntimeError("Hygon host prebuild requires a fresh interpreter")
    root = source / "torch_fl"
    conf = root / "configs/backends_hygon.conf"
    if not conf.is_file():
        raise FileNotFoundError(conf)
    package = ModuleType("torch_fl")
    package.__path__ = [str(root)]
    package.backend_config_path = lambda: str(conf)
    build = ModuleType("torch_fl._build_config")
    # The Hygon integration builder enables FlagGems, the vendor kernels,
    # and Native Host in build_native_hosts_ci.sh.
    build.PLATFORM = "dcu"
    build.ACCELERATOR = "hygon"
    build.KERNELS = ("flaggems", "vendor")
    build.NATIVE_HOSTS = True
    build.NATIVE_VENDOR = True
    package._build_config = build
    sys.modules["torch_fl"] = package
    sys.modules[build.__name__] = build


def main(build_root):
    source = Path.cwd()
    prepare_source_package(source)

    import flag_gems
    from setuptools import Distribution
    from torch_fl.compat.flaggems.runtime import prepare_launches
    from torch_fl.native_host.backend import WHEEL_PACKAGE
    from torch_fl.native_host.build import stage_python_hosts, translate_python_hosts

    if flag_gems.vendor_name != "hygon":
        raise RuntimeError("FlagGems must select Hygon for the host prebuild")
    prepare_launches("hygon")
    platform = f"{sysconfig.get_platform()}-{sys.implementation.cache_tag}"
    destination = build_root / "build" / f"lib.{platform}"
    temporary = build_root / "build" / f"temp.{platform}" / "native_hosts"
    sources = temporary / "sources"
    package = destination.joinpath(*WHEEL_PACKAGE.split("."))
    sources.mkdir(parents=True)
    package.mkdir(parents=True)
    os.chdir(destination)
    jobs = min(8, int(os.environ.get("FLAGOS_BUILD_JOBS", "4")))
    manifest = {"modules": {}, "closures": {}}
    python_hosts = stage_python_hosts(source, sources, package, WHEEL_PACKAGE, manifest)
    extensions = translate_python_hosts(python_hosts, jobs)
    distribution = Distribution(
        {"name": "torch-fl-host-probe", "ext_modules": extensions}
    )
    command = distribution.get_command_obj("build_ext")
    command.build_lib = str(destination)
    command.build_temp = str(temporary / "objects")
    command.parallel = jobs
    command.ensure_finalized()
    command.run()
    print(
        f"Prepared {len(extensions)} CPython extensions covering {len(manifest['ops'])} operators.",
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
