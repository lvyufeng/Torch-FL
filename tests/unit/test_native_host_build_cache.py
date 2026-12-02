# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "native_host_ci_cache", ROOT / ".github/scripts/native_host_ci_cache.py"
)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


@pytest.fixture(autouse=True)
def default_cache_vendor(monkeypatch):
    monkeypatch.setenv("FLAGOS_ACCELERATOR", "dcu")


def integration_steps():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/integration-tests.yml").read_text()
    )
    return workflow["jobs"]["integration-tests"]["steps"]


@pytest.mark.parametrize("vendor", ("hygon", "thead"))
@pytest.mark.parametrize("success", (True, False))
def test_cpython_prebuild_seals_only_completed_cache(
    tmp_path, monkeypatch, vendor, success
):
    directory = tmp_path / "compiler-cache"
    headers = tmp_path / "verified-headers"
    headers.mkdir()
    monkeypatch.setenv("FLAGOS_ACCELERATOR", vendor)
    monkeypatch.setenv("TORCH_FL_THEAD_CPYTHON_HEADERS", str(headers))
    sealed = []

    def prepare(source, temporary, resources, **options):
        assert source == Path.cwd()
        assert options == {"directory": directory, "snapshot": True}
        return {
            "CYTHON_CACHE_DIR": str(directory / "cython"),
            "_TORCH_FL_NATIVE_HOST_CCACHE": str(temporary / "ccache"),
            "CC": "gcc -fPIC",
            "LC_CTYPE": "C.UTF-8",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }

    def run(command, *, env, check):
        assert check and Path(command[1]).name == "prebuild_native_hosts.py"
        assert command[2] == vendor
        assert env["CCACHE_BASEDIR"] == command[-1]
        compiler = "gcc -fPIC" if vendor == "hygon" else "gcc"
        assert env["CC"].endswith(f"{compiler} -ffile-prefix-map={command[-1]}=.")
        locale = "en_US.UTF-8" if vendor == "hygon" else "C.UTF-8"
        assert env["LANG"] == env["LC_ALL"] == locale
        if vendor == "thead":
            assert env["_TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS"] == str(headers)
            assert " -O3 " in env["CFLAGS"]
        assert "LC_CTYPE" not in env
        if not success:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(CACHE, "cache_environment", prepare)
    monkeypatch.setattr(CACHE, "cache_stats", lambda _: {})
    monkeypatch.setattr(CACHE.subprocess, "run", run)
    monkeypatch.setattr(
        CACHE, "seal_snapshot", lambda path, source: sealed.append(path)
    )
    if success:
        CACHE.prebuild_cpython(directory)
        assert sealed == [directory]
    else:
        with pytest.raises(subprocess.CalledProcessError):
            CACHE.prebuild_cpython(directory)
        assert not sealed


def test_native_host_ci_only_builds_with_a_verified_restored_cache():
    steps = integration_steps()
    prepare = next(step for step in steps if step.get("id") == "native-host-cache")
    cpu = next(step for step in steps if step.get("id") == "native-host-cpu-seed")
    late = next(step for step in steps if step.get("id") == "native-host-late-seed")
    restore = next(
        step for step in steps if step.get("id") == "native-host-cache-restore"
    )
    build = next(step for step in steps if step.get("id") == "build")
    verify = next(
        step for step in steps if step.get("id") == "native-host-cache-verify"
    )
    integration = next(step for step in steps if step.get("id") == "integration-tests")
    eligibility = next(
        step for step in steps if step.get("id") == "native-host-cache-ready"
    )
    save = next(step for step in steps if step.get("name") == "Save Native Host cache")
    cache_dir = integration["env"]["TORCH_FL_CI_NATIVE_HOST_CACHE_DIR"]

    assert (
        steps.index(prepare)
        < steps.index(cpu)
        < steps.index(late)
        < steps.index(restore)
        < steps.index(verify)
        < steps.index(build)
        < steps.index(integration)
    )
    for key in (
        "TORCH_FL_CI_NATIVE_HOST_CACHE_SNAPSHOT",
        "TORCH_FL_CI_NATIVE_HOST_CACHE_SOURCE",
    ):
        assert build["env"][key] == integration["env"][key]
    assert build["env"]["TORCH_FL_CI_NATIVE_HOST_CACHE_DIR"] == cache_dir
    assert "inputs.platform == 'hygon'" in prepare["if"]
    assert "inputs.platform == 'thead'" in prepare["if"]
    assert "TORCH_FL_CI_NATIVE_HOST_CACHE == '1'" in prepare["if"]
    assert "'native_host_build'" in prepare["if"]
    assert cpu["env"]["CACHE_PLATFORM"] == "${{ inputs.platform }}"
    assert '--ready-cpu "$CACHE_PLATFORM"' in cpu["run"]
    assert "github.event_name == 'push'" in cpu["if"]
    assert "github.ref == 'refs/heads/main'" in cpu["if"]
    assert "(inputs.checkout_ref || github.sha) == github.workflow_sha" in cpu["if"]
    assert "steps.native-host-cpu-seed.outputs.restore_run == ''" in late["if"]
    assert "github.run_attempt == 1" in late["if"]
    assert "steps.native-host-cache.outputs.restore_run == ''" in late["if"]
    assert "(inputs.checkout_ref || github.sha) == github.workflow_sha" in late["if"]
    assert (
        "(inputs.checkout_repository || github.repository) == github.repository"
        in late["if"]
    )
    for first_or_late in (
        "native-host-cache",
        "native-host-late-seed",
        "native-host-cpu-seed",
    ):
        assert f"steps.{first_or_late}.outputs.restore_run != ''" in restore["if"]
        assert f"steps.{first_or_late}.outputs.restore_run" in restore["with"]["run-id"]
        assert f"steps.{first_or_late}.outputs.restore_name" in restore["with"]["name"]
    assert restore["with"]["github-token"] == (
        "${{ github.run_attempt == 1 && github.token || '' }}"
    )
    assert restore["with"]["path"].endswith("/restored")
    assert verify["if"] == "steps.native-host-cache-restore.outcome == 'success'"
    assert verify["env"]["CACHE_DIR"] == restore["with"]["path"]
    assert (
        "steps.native-host-cache-verify.outcome == 'success' && 'restored' || 'fresh'"
        in cache_dir
    )
    assert save["with"]["name"] == "${{ steps.native-host-cache.outputs.artifact }}"
    assert save["with"]["path"] == "${{ steps.native-host-cache-ready.outputs.path }}/"
    assert "steps.native-host-cache-verify.outcome != 'success'" in eligibility["if"]
    assert "!cancelled()" in eligibility["if"]
    assert "!cancelled()" in save["if"]
    assert "steps.native-host-cache-ready.outputs.path != ''" in save["if"]
    assert all(step["continue-on-error"] for step in (cpu, late, restore, verify, save))


@pytest.mark.parametrize("vendor", ("hygon", "thead"))
def test_cpu_prebuild_never_blocks_hardware_or_parity(vendor):
    main = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    name = f"{vendor}-cpu-prebuild"
    job = main[name]
    assert job["needs"] == "resolve-checkout"
    assert "github.event_name == 'push'" in job["if"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "github.run_attempt == 1" in job["if"]
    for existing in ("discover-platforms", "platform-pipeline", "ci-complete"):
        assert name not in main[existing]["needs"]
    recipe = yaml.safe_load((ROOT / job["uses"]).read_text())["jobs"]["prepare"]
    assert recipe["runs-on"] == "ubuntu-24.04"
    assert recipe["continue-on-error"] is True
    assert recipe["steps"][-1]["with"]["name"] == f"{vendor}-native-host-cpu-cache-v2"


@pytest.mark.parametrize("vendor", ["hygon", "thead"])
@pytest.mark.parametrize(
    ("producer", "attempt", "seed", "restore_run", "restore_main"),
    [
        (False, 1, "", None, False),
        (False, 1, "123", "123", True),
        (False, 1, "456", None, False),
        (False, 1, "not-a-run", None, False),
        (False, 2, "123", "456", False),
        (True, 1, "123", "123", True),
        (True, 2, "123", "456", True),
    ],
)
def test_native_host_ci_selects_cache_by_event_and_attempt(
    tmp_path, vendor, producer, attempt, seed, restore_run, restore_main
):
    prepare = next(
        step for step in integration_steps() if step.get("id") == "native-host-cache"
    )
    condition = prepare["env"]["MAIN_SEED_PRODUCER"]
    assert "github.event_name == 'push'" in condition
    assert "github.ref == 'refs/heads/main'" in condition
    assert (
        "(inputs.checkout_repository || github.repository) == github.repository"
        in condition
    )
    assert "(inputs.checkout_ref || github.sha) == github.sha" in condition
    output = tmp_path / "output"
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    subprocess.run(
        ["bash", "-e", "-c", prepare["run"]],
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_WORKSPACE": str(workspace),
            "RUNNER_WORKSPACE": str(workspace),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_RUN_ID": "456",
            "GITHUB_RUN_ATTEMPT": str(attempt),
            "CACHE_PLATFORM": vendor,
            "MAIN_SEED_PRODUCER": str(producer).lower(),
            "MAIN_SEED_RUN": seed,
        },
        check=True,
        timeout=10,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    main_artifact = f"{vendor}-native-host-main-cache-v2"
    attempt_artifact = f"{vendor}-native-host-cache-v2"
    assert values["artifact"] == (main_artifact if producer else attempt_artifact)
    assert values.get("restore_run") == restore_run
    if restore_run:
        expected_artifact = main_artifact if restore_main else attempt_artifact
        assert values["restore_name"] == expected_artifact
    else:
        assert "restore_name" not in values


@pytest.mark.parametrize("accelerator", ["dcu", "ppu"])
@pytest.mark.parametrize("build_status", [None, "not_run", "failed", "passed"])
@pytest.mark.parametrize("default_installed", [False, True])
def test_native_host_ci_saves_only_a_validated_build_cache(
    tmp_path, accelerator, build_status, default_installed
):
    script = next(
        step["run"]
        for step in integration_steps()
        if step.get("id") == "native-host-cache-ready"
    )
    output = tmp_path / "output"
    output.touch()
    directory = tmp_path / "cache"
    directory.mkdir()
    (directory / "objects").mkdir()
    (directory / "objects/entry").write_bytes(b"compiled object")
    if build_status is not None:
        groups = [
            {"group_id": "native_host_build", "status": build_status},
            {"group_id": "common_regression", "status": "failed"},
        ]
        (tmp_path / "groups.json").write_text(json.dumps({"groups": groups}))

    subprocess.run(
        ["bash", "-e", "-c", script],
        env={
            **os.environ,
            "FLAGOS_ACCELERATOR": accelerator,
            "FLAGCICD_REPORT_DIR": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "DEFAULT_WHEEL_INSTALLED": str(default_installed).lower(),
            "CACHE_DIR": str(directory),
        },
        cwd=ROOT,
        check=True,
        timeout=10,
    )

    can_publish = default_installed or build_status == "passed"
    assert output.read_text() == (f"path={directory}\n" if can_publish else "")
    assert (directory / CACHE.MANIFEST_NAME).is_file() == can_publish


@pytest.mark.parametrize("accelerator", ["dcu", "ppu"])
def test_verified_snapshot_has_the_same_namespace_on_main_and_pull_requests(
    tmp_path, monkeypatch, accelerator
):
    # The Hygon CI image uses Python 3.10, without hashlib.file_digest.
    monkeypatch.delattr(CACHE.hashlib, "file_digest", raising=False)
    monkeypatch.setenv("FLAGOS_ACCELERATOR", accelerator)
    directory = tmp_path / "snapshot"
    (directory / "cython/compiler").mkdir(parents=True)
    (directory / "cython/compiler/example.gz").write_bytes(b"generated C")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image:version")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    CACHE.seal_snapshot(directory, ROOT)
    old_local = CACHE.cache_namespace(ROOT, snapshot=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_REF", "refs/pull/18/merge")
    CACHE.verify_snapshot(directory, ROOT)
    assert old_local != CACHE.cache_namespace(ROOT, snapshot=False)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "corrupt",
        "extra",
        "symlink",
        "different-image",
        "different-pins",
        "different-version",
        "different-vendor",
    ],
)
def test_native_host_snapshot_rejects_a_bad_transfer_or_different_cohort(
    tmp_path, monkeypatch, change
):
    directory = tmp_path / "snapshot"
    (directory / "objects").mkdir(parents=True)
    entry = directory / "objects/object"
    entry.write_bytes(b"build object")
    source = tmp_path / "source"
    pins = source / ".github/version-pins.env"
    pins.parent.mkdir(parents=True)
    pins.write_text("VERSION=1\n")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image:version")
    CACHE.seal_snapshot(directory, source)
    if change == "missing":
        entry.unlink()
    elif change == "corrupt":
        entry.write_bytes(b"changed build object")
    elif change == "extra":
        (directory / "objects/extra").touch()
    elif change == "symlink":
        (directory / "objects/extra").symlink_to(entry)
    elif change == "different-image":
        monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image:changed")
    elif change == "different-pins":
        pins.write_text("VERSION=2\n")
    elif change == "different-vendor":
        monkeypatch.setenv("FLAGOS_ACCELERATOR", "ppu")
    else:
        monkeypatch.setattr(CACHE.importlib.metadata, "version", lambda name: "99.0")
    with pytest.raises(ValueError, match="Native Host cache|Unexpected symlink"):
        CACHE.verify_snapshot(directory, source)


@pytest.mark.parametrize(
    ("vendor", "accelerator"), [("hygon", "dcu"), ("thead", "ppu")]
)
def test_independent_build_roots_share_the_runner_cache(
    tmp_path, monkeypatch, vendor, accelerator
):
    cache = tmp_path / "runner" / "work" / ".torch-fl-native-host-cache" / vendor
    monkeypatch.setenv("FLAGOS_ACCELERATOR", accelerator)
    checkout = tmp_path / "runner" / "work" / "Torch-FL" / "Torch-FL"
    monkeypatch.setenv("GITHUB_WORKSPACE", str(checkout))
    monkeypatch.delenv("RUNNER_WORKSPACE", raising=False)
    monkeypatch.delenv("TORCH_FL_CI_NATIVE_HOST_CACHE_DIR", raising=False)
    monkeypatch.setenv("GITHUB_REF", "refs/pull/10/merge")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image@sha256:first")
    monkeypatch.delenv("CMAKE_C_COMPILER_LAUNCHER", raising=False)
    monkeypatch.delenv("CMAKE_CXX_COMPILER_LAUNCHER", raising=False)
    monkeypatch.setattr(CACHE, "prepare_ccache", lambda _, work: work / "ccache")
    environments = []
    for name, sha in (("cold", "first"), ("warm", "second")):
        monkeypatch.setenv("GITHUB_SHA", sha)
        source = tmp_path / name / "source"
        (source / ".github").mkdir(parents=True)
        (source / ".github/version-pins.env").write_text("PINNED=1\n")
        tools = tmp_path / name / "tools"
        tools.mkdir()
        with ExitStack() as resources:
            environments.append(CACHE.cache_environment(source, tools, resources))
    first, second = environments
    assert first["CCACHE_BASEDIR"] != second["CCACHE_BASEDIR"]
    assert first["CCACHE_STATSLOG"] != second["CCACHE_STATSLOG"]
    assert first["CCACHE_NAMESPACE"] == second["CCACHE_NAMESPACE"]
    assert first["CCACHE_DIR"] == second["CCACHE_DIR"] == str(cache / "objects")
    for environment in (first, second):
        assert (
            environment["CMAKE_C_COMPILER_LAUNCHER"]
            == environment["CMAKE_CXX_COMPILER_LAUNCHER"]
            == environment["_TORCH_FL_NATIVE_HOST_CCACHE"]
        )
    assert (
        first["CYTHON_CACHE_DIR"] == second["CYTHON_CACHE_DIR"] == str(cache / "cython")
    )
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image@sha256:second")
    with ExitStack() as resources:
        changed = CACHE.cache_environment(source, tools, resources)
    assert changed["CCACHE_NAMESPACE"] != second["CCACHE_NAMESPACE"]


def test_cython_and_compiler_caches_can_fall_back_independently(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TORCH_FL_CI_NATIVE_HOST_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CYTHON_CACHE_DIR", raising=False)
    monkeypatch.delenv("_TORCH_FL_NATIVE_HOST_CCACHE", raising=False)
    monkeypatch.delenv("CMAKE_C_COMPILER_LAUNCHER", raising=False)
    monkeypatch.setenv("CMAKE_CXX_COMPILER_LAUNCHER", "custom-launcher")
    source = tmp_path / "source"
    (source / ".github").mkdir(parents=True)
    (source / ".github/version-pins.env").touch()
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    def missing_binary(*_args):
        raise OSError("download unavailable")

    monkeypatch.setattr(CACHE, "prepare_ccache", missing_binary)
    with ExitStack() as writer, ExitStack() as reader:
        environment = CACHE.cache_environment(source, first, writer)
        assert "CYTHON_CACHE_DIR" in environment
        assert "_TORCH_FL_NATIVE_HOST_CCACHE" not in environment
        assert "CMAKE_C_COMPILER_LAUNCHER" not in environment
        assert environment["CMAKE_CXX_COMPILER_LAUNCHER"] == "custom-launcher"
        monkeypatch.setattr(CACHE, "prepare_ccache", lambda _, work: work / "ccache")
        environment = CACHE.cache_environment(source, second, reader)
        assert "CYTHON_CACHE_DIR" not in environment
        assert "_TORCH_FL_NATIVE_HOST_CCACHE" in environment
        assert environment["CMAKE_CXX_COMPILER_LAUNCHER"] == "custom-launcher"


@pytest.mark.parametrize("valid", [True, False])
def test_ccache_archive_is_checked_before_use(tmp_path, monkeypatch, valid):
    monkeypatch.setattr(CACHE.shutil, "which", lambda _: None)
    monkeypatch.setattr(CACHE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(CACHE.platform, "machine", lambda: "x86_64")
    binary = b"pinned ccache executable"
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        member = tarfile.TarInfo(f"{CACHE.CCACHE_RELEASE}/ccache")
        member.size = len(binary)
        archive.addfile(member, io.BytesIO(binary))
    data = stream.getvalue()
    monkeypatch.setattr(CACHE, "CCACHE_SHA256", hashlib.sha256(data).hexdigest())
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    saved = cache_root / CACHE.CCACHE_ARCHIVE
    saved.write_bytes(b"partial archive")
    tools = tmp_path / "tools"
    tools.mkdir()
    calls = []

    def download(command, **_kwargs):
        calls.append(command)
        Path(command[command.index("--output") + 1]).write_bytes(
            data if valid else b"unexpected bytes"
        )

    monkeypatch.setattr(CACHE.subprocess, "run", download)
    if valid:
        assert CACHE.prepare_ccache(cache_root, tools).read_bytes() == binary
        assert CACHE.prepare_ccache(cache_root, tools).read_bytes() == binary
        assert saved.read_bytes() == data
    else:
        with pytest.raises(ValueError, match="SHA256"):
            CACHE.prepare_ccache(cache_root, tools)
        assert not (tools / "ccache").exists()
        assert saved.read_bytes() == b"partial archive"
    assert len(calls) == 1


@pytest.mark.parametrize("cache_available", [True, False])
def test_wheel_build_keeps_its_result_and_records_cache_stats(
    tmp_path, monkeypatch, cache_available
):
    def configure(_source, tools, _resources):
        if not cache_available:
            return {}
        return {
            "_TORCH_FL_NATIVE_HOST_CCACHE": str(tools / "ccache"),
            "CCACHE_STATSLOG": str(tools / "stats"),
        }

    def run(command, *, env, **_kwargs):
        if command[-1] == "--print-log-stats":
            return subprocess.CompletedProcess(command, 0, "direct_cache_hit\t2\n")
        assert command[1:] == ["setup.py", "bdist_wheel", "--dist-dir", str(tmp_path)]
        if cache_available:
            Path(env["CCACHE_STATSLOG"]).touch()
        else:
            assert env == {}
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(CACHE, "cache_environment", configure)
    monkeypatch.setattr(CACHE.subprocess, "run", run)
    assert CACHE.build(tmp_path) == 7
    report = json.loads((tmp_path / "native-host-cache.json").read_text())
    assert report["ccache_enabled"] is cache_available
    assert report["ccache"] == ({"direct_cache_hit": 2} if cache_available else {})
