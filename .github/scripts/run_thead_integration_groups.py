# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the T-Head profiler alongside regression groups on disjoint devices."""

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path


STARTUP = ("environment", "autoload_contract", "multi_device_contracts")
PROFILER = "profiler_contract"
WHEEL_RECEIPT = "native_host_build"
GROUPS = (
    *STARTUP,
    "portable_top_level_contracts",
    "vendor_ops",
    "reference_ops",
    "flaggems_ops",
    "flaggems_python_override",
    "factory_ops",
    "math_bits_contract",
    PROFILER,
    "runtime_conformance",
    "flaggems_conformance",
    WHEEL_RECEIPT,
    "common_regression",
    "eager_ops_regression",
)
DEVICE_MASK = "CUDA_VISIBLE_DEVICES"


def visible_ppu_buses():
    runtime = ctypes.CDLL(str(Path(os.environ["CUDA_HOME"], "lib64", "libcudart.so")))
    count = ctypes.c_int()
    status = runtime.cudaGetDeviceCount(ctypes.byref(count))
    if status != 0:
        raise RuntimeError(f"cudaGetDeviceCount returned {status}")

    from torch_fl import flagos

    if flagos.device_count() != count.value:
        raise RuntimeError("Torch-FL and the PPU runtime disagree on device visibility")

    buses = []
    for device in range(count.value):
        bus = ctypes.create_string_buffer(64)
        status = runtime.cudaDeviceGetPCIBusId(bus, len(bus), device)
        if status != 0 or not bus.value:
            raise RuntimeError(f"Could not identify T-Head device {device} ({status})")
        buses.append(bus.value.decode("ascii"))
    return buses


def verified_masks(environment):
    def probe(env):
        output = subprocess.check_output(
            [sys.executable, __file__], env=env, text=True, timeout=15
        )
        return json.loads(output)

    if DEVICE_MASK in environment:
        return None
    try:
        buses = probe(environment)
        # Some regression tests exercise flagos:1. Reserve one separate device
        # while keeping logical devices 0 and 1 available to those tests.
        if len(buses) < 3 or len(buses) != len(set(buses)):
            return None
        regression = ",".join(map(str, range(len(buses) - 1)))
        profiler = str(len(buses) - 1)
        if probe({**environment, DEVICE_MASK: regression}) != buses[:-1]:
            return None
        if probe({**environment, DEVICE_MASK: profiler}) != buses[-1:]:
            return None
        return regression, profiler
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Could not verify T-Head device isolation ({error})", flush=True)
        return None


def run_thead_groups(records, environment, workdir, run_group):
    """Use the serial runner when the plan or either device mask differs."""
    if not workdir or not environment.get("FLAGCICD_REPORT_DIR"):
        return False
    if tuple(record["group_id"] for record in records) != GROUPS:
        return False
    if any(DEVICE_MASK in record["environment"] for record in records):
        return False
    masks = verified_masks(environment)
    if masks is None:
        print(
            "Running T-Head integration serially without verified device masks",
            flush=True,
        )
        return False

    receipt = GROUPS.index(WHEEL_RECEIPT)
    profiler = GROUPS.index(PROFILER)
    for index in range(len(STARTUP)):
        run_group(index)
    run_group(receipt)

    cancel = threading.Event()
    with tempfile.TemporaryDirectory(
        prefix="flagcicd-thead-profiler-", dir=environment.get("RUNNER_TEMP")
    ) as scratch, ThreadPoolExecutor(max_workers=1) as pool:
        root = Path(scratch)
        profile_workdir = shutil.copytree(workdir, root / "work", symlinks=True)
        profiler_env = {
            DEVICE_MASK: masks[1],
            "FLAGGEMS_CACHE_DIR": str(root / "flaggems"),
            "TRITON_CACHE_DIR": str(root / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "TRITON_PRINT_AUTOTUNING": "1",
        }

        def run_profiler():
            try:
                run_group(
                    profiler,
                    cancel,
                    extra_environment=profiler_env,
                    group_workdir=profile_workdir,
                )
            except BaseException:
                cancel.set()
                raise

        profile = pool.submit(run_profiler)
        try:
            for index in range(len(STARTUP), len(GROUPS)):
                if index in (receipt, profiler):
                    continue
                if cancel.is_set():
                    profile.result()
                run_group(index, cancel, extra_environment={DEVICE_MASK: masks[0]})
            profile.result()
        except CancelledError:
            profile.result()
            raise
        finally:
            cancel.set()
    return True


if __name__ == "__main__":
    print(json.dumps(visible_ppu_buses()))
