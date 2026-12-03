# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the serial scheduler with real compiler output and a simulated device query."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import run_integration_tests as integration
import run_thead_integration_groups as scheduler


def binary_hashes(directory):
    files = json.loads((directory / "cohort.json").read_text())["files"]
    return {name: digest for name, digest in files.items() if name.endswith(".hgbin")}


def main():
    state = Path(os.environ["RUNNER_TEMP"], "thead-profiler-cpu")
    expected = binary_hashes(state / "previous")
    assert len(expected) == 22 and expected == binary_hashes(state / "portable")
    source = state / "scheduler-input"
    source.mkdir()
    (state / "portable").rename(source / "thead-profiler-cpu")
    candidate = source / "thead-profiler-cpu"
    cohort = json.loads((candidate / "cohort.json").read_text())["cohort"]
    env = {
        **os.environ,
        "PPU_SDK": str(state / "sdk"),
        "REPORT_PLATFORM": "thead",
        "FLAGCICD_NATIVE_HOST_DEFAULT": "1",
        "FLAGCICD_THEAD_OVERLAP_PROFILER": "1",
        "FLAGCICD_REPORT_DIR": str(state / "reports"),
        "TORCH_FL_THEAD_PROFILER_CACHE_DIR": str(source),
        "CUDA_VISIBLE_DEVICES": "0,1",
    }
    workdir = Path.cwd()
    group_ids = scheduler.GROUPS
    records = [{"group_id": group, "environment": {}} for group in group_ids]
    check_output = subprocess.check_output
    seen = []

    def device_query(command, **kwargs):
        if command[-1] != "--profiler-cache-identity":
            return check_output(command, **kwargs)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
        return json.dumps(
            {
                "compiler": cohort["compiler"],
                "target": cohort["target"],
                "dependencies": cohort["versions"],
            }
        )

    def group(index, cancel=None, *, extra_environment=None, group_workdir=None):
        name = group_ids[index]
        seen.append(name)
        if name != scheduler.PROFILER:
            return
        assert (
            "CUDA_VISIBLE_DEVICES" not in extra_environment and group_workdir == workdir
        )
        runtime = Path(extra_environment["TRITON_CACHE_DIR"]).parent
        for name, expected_digest in expected.items():
            with (runtime / name).open("rb") as kernel:
                assert (
                    hashlib.file_digest(kernel, "sha256").hexdigest() == expected_digest
                )

    def unexpected_precompile(*_):
        raise AssertionError("the serial scheduler recompiled a warm profiler cache")

    with patch.object(
        scheduler.subprocess, "check_output", side_effect=device_query
    ), patch.object(integration, "run_command", side_effect=unexpected_precompile):
        integration.run_groups(records, env, group, workdir)
    assert seen == list(group_ids)
    print(
        "The serial scheduler restored 22 verified PPU binaries and invoked all 16 groups in manifest order."
    )


if __name__ == "__main__":
    main()
