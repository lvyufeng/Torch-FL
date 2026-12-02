#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build a Native Host wheel or prebuild its compiler cache."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time


CCACHE_VERSION = "4.14.3"
CCACHE_RELEASE = f"ccache-{CCACHE_VERSION}-linux-x86_64-musl-static"
CCACHE_ARCHIVE = f"{CCACHE_RELEASE}.tar.gz"
CCACHE_URL = f"https://github.com/ccache/ccache/releases/download/v{CCACHE_VERSION}/{CCACHE_ARCHIVE}"
CCACHE_SHA256 = "e4583fd653b794a480b9915358679a75cdd7a7010dd865eaf4cbdc61e665a3f0"
MANIFEST_NAME = "cache-manifest.json"


def cache_vendor():
    accelerator = os.environ.get("FLAGOS_ACCELERATOR")
    vendor = {"dcu": "hygon", "ppu": "thead"}.get(accelerator, accelerator)
    if vendor not in {"hygon", "thead"}:
        raise ValueError(f"Native Host CI cache is unavailable for {accelerator!r}")
    return vendor


def cache_namespace(source, *, snapshot):
    scope = [os.environ.get("GITHUB_REPOSITORY", "")]
    if snapshot:
        scope.extend((f"{cache_vendor()}-native-host-cache-v2", CCACHE_VERSION))
        for distribution in ("torch", "flag-gems", "flagtree"):
            try:
                scope.append(importlib.metadata.version(distribution))
            except importlib.metadata.PackageNotFoundError:
                scope.append(None)
    else:
        scope.extend(
            os.environ.get(key, "") for key in ("GITHUB_EVENT_NAME", "GITHUB_REF")
        )
    scope.extend(
        (
            os.environ.get("TORCH_FL_CI_IMAGE", ""),
            platform.machine(),
            sysconfig.get_config_var("SOABI"),
            hashlib.sha256(
                (source / ".github/version-pins.env").read_bytes()
            ).hexdigest(),
        )
    )
    return hashlib.sha256(json.dumps(scope).encode()).hexdigest()


def snapshot_files(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Native Host cache directory is missing or invalid")
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in Native Host cache: {relative}")
        # upload-artifact's default excludes hidden paths such as the Cython lock.
        if relative.as_posix() == MANIFEST_NAME or any(
            part.startswith(".") for part in relative.parts
        ):
            continue
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[relative.as_posix()] = digest.hexdigest()
    if not any(name.startswith(("cython/compiler/", "objects/")) for name in files):
        raise ValueError("Native Host cache has no compiler entries")
    return files


def seal_snapshot(directory, source):
    path = directory / MANIFEST_NAME
    if path.is_symlink():
        raise ValueError("Native Host cache manifest is a symlink")
    manifest = {
        "namespace": cache_namespace(source, snapshot=True),
        "files": snapshot_files(directory),
    }
    path.write_text(json.dumps(manifest, sort_keys=True) + "\n")


def verify_snapshot(directory, source):
    path = directory / MANIFEST_NAME
    if path.is_symlink():
        raise ValueError("Native Host cache manifest is a symlink")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("namespace") != cache_namespace(
        source, snapshot=True
    ):
        raise ValueError("Native Host cache build cohort differs")
    files = snapshot_files(directory)
    if manifest.get("files") != files:
        raise ValueError("Native Host cache contents differ from their manifest")
    print(f"Verified {len(files)} Native Host cache files.", flush=True)


def prepare_ccache(cache_root, temporary):
    """Use the image's pinned ccache or a verified copy of the upstream release."""
    installed = shutil.which("ccache")
    if installed:
        info = subprocess.run(
            [installed, "--version"], capture_output=True, text=True, timeout=5
        )
        if info.returncode == 0 and info.stdout.startswith(
            f"ccache version {CCACHE_VERSION}\n"
        ):
            return Path(installed)

    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("the pinned ccache binary requires Linux x86_64")
    saved_archive = cache_root / CCACHE_ARCHIVE
    data = saved_archive.read_bytes() if saved_archive.is_file() else b""
    if hashlib.sha256(data).hexdigest() != CCACHE_SHA256:
        with tempfile.TemporaryDirectory(dir=cache_root) as staging:
            archive = Path(staging) / CCACHE_ARCHIVE
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--connect-timeout",
                    "5",
                    "--max-time",
                    "20",
                    "--output",
                    str(archive),
                    CCACHE_URL,
                ],
                check=True,
                timeout=25,
            )
            data = archive.read_bytes()
            if hashlib.sha256(data).hexdigest() != CCACHE_SHA256:
                raise ValueError("ccache archive SHA256 differs from its release pin")
            archive.replace(saved_archive)

    binary = temporary / "ccache"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        with bundle.extractfile(f"{CCACHE_RELEASE}/ccache") as source, binary.open(
            "wb"
        ) as out:
            shutil.copyfileobj(source, out)
    binary.chmod(0o755)
    return binary


def cache_environment(source, temporary, resources, *, directory=None, snapshot=None):
    checkout = Path(os.environ["GITHUB_WORKSPACE"])
    runner_workspace = Path(os.environ.get("RUNNER_WORKSPACE") or checkout.parent)
    root = Path(
        directory
        or os.environ.get("TORCH_FL_CI_NATIVE_HOST_CACHE_DIR")
        or runner_workspace.parent / ".torch-fl-native-host-cache" / cache_vendor()
    ).absolute()
    objects = root / "objects"
    cython = root / "cython"
    environment = os.environ.copy()
    environment.pop("CYTHON_CACHE_DIR", None)
    environment.pop("_TORCH_FL_NATIVE_HOST_CCACHE", None)
    environment.pop("_TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS", None)
    try:
        cython.mkdir(parents=True, exist_ok=True)
        # Cython writes each entry through a fixed temporary filename.
        lock = resources.enter_context((cython / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (cython / "compiler").mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=cython / "compiler"):
            pass
        environment["CYTHON_CACHE_DIR"] = str(cython)
    except OSError as error:
        print(
            f"::warning::Runner-local Cython cache unavailable ({error}).", flush=True
        )

    try:
        objects.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=objects):
            pass
        binary = prepare_ccache(root, temporary)
        config = temporary / "ccache.conf"
        config.touch()
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        print(f"::warning::Native Host ccache unavailable ({error}).", flush=True)
        return environment

    # Workflow snapshots enter a private directory after verification. The
    # compatible compiler inputs can then share a namespace across refs.
    if snapshot is None:
        snapshot = os.environ.get("TORCH_FL_CI_NATIVE_HOST_CACHE_SNAPSHOT") == "1"
    namespace = cache_namespace(source, snapshot=snapshot)
    if cache_vendor() == "thead":
        for category in ("LC_CTYPE", "LC_MESSAGES", "LANGUAGE"):
            environment.pop(category, None)
        environment.update(LANG="C.UTF-8", LC_ALL="C.UTF-8")
        if headers := sysconfig.get_config_var("INCLUDEPY"):
            environment["_TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS"] = headers
    # setup.py configures CMake in a fresh build directory before it compiles
    # the generated Native Host extensions.
    for language in ("C", "CXX"):
        environment.setdefault(f"CMAKE_{language}_COMPILER_LAUNCHER", str(binary))
    return {
        **environment,
        "_TORCH_FL_NATIVE_HOST_CCACHE": str(binary),
        "CCACHE_BASEDIR": str(source),
        "CCACHE_COMPILERCHECK": "content",
        "CCACHE_CONFIGPATH": str(config),
        "CCACHE_DIR": str(objects),
        "CCACHE_MAXSIZE": "4G",
        "CCACHE_NAMESPACE": namespace,
        "CCACHE_STATSLOG": str(temporary / "ccache.stats"),
    }


def cache_stats(environment):
    if not Path(environment["CCACHE_STATSLOG"]).is_file():
        return {}
    result = subprocess.run(
        [environment["_TORCH_FL_NATIVE_HOST_CCACHE"], "--print-log-stats"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return {
        name: int(value)
        for name, value in (line.split() for line in result.stdout.splitlines())
    }


def build(evidence):
    start = time.monotonic()
    stats = {}
    with tempfile.TemporaryDirectory(
        prefix="torch-fl-ccache.", dir=os.environ.get("RUNNER_TEMP")
    ) as temporary, ExitStack() as resources:
        environment = cache_environment(Path.cwd(), Path(temporary), resources)
        build_start = time.monotonic()
        result = subprocess.run(
            [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(evidence)],
            env=environment,
        )
        duration = time.monotonic() - build_start
        ccache_enabled = "_TORCH_FL_NATIVE_HOST_CCACHE" in environment
        if ccache_enabled:
            try:
                stats = cache_stats(environment)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"::warning::Could not read ccache statistics ({error}).")
    report = {
        "ccache_enabled": ccache_enabled,
        "cython_enabled": bool(environment.get("CYTHON_CACHE_DIR")),
        "prepare_seconds": round(build_start - start, 2),
        "build_seconds": round(duration, 2),
        "source": os.environ.get("TORCH_FL_CI_NATIVE_HOST_CACHE_SOURCE", "local"),
        "ccache": stats,
    }
    message = json.dumps(report)
    print(f"Native Host build cache: {message}")
    (evidence / "native-host-cache.json").write_text(message + "\n")
    return result.returncode


def prebuild_cpython(directory):
    vendor = cache_vendor()
    directory = directory.resolve()
    source = Path.cwd()
    with tempfile.TemporaryDirectory(
        prefix="torch-fl-cpython.", dir=os.environ.get("RUNNER_TEMP")
    ) as temporary, ExitStack() as resources:
        environment = cache_environment(
            source, Path(temporary), resources, directory=directory, snapshot=True
        )
        compiler_cache = environment.get("_TORCH_FL_NATIVE_HOST_CCACHE")
        if not compiler_cache or not environment.get("CYTHON_CACHE_DIR"):
            raise ValueError("CPython prebuild requires both compiler caches")
        # ccache includes the compiler diagnostic locale in its key. Use the
        # same locale as the wheel build.
        for category in ("LC_CTYPE", "LC_MESSAGES"):
            environment.pop(category, None)
        environment.update(
            CCACHE_BASEDIR=temporary,
            GEMS_VENDOR=vendor,
            FLAGTREE_BACKEND={"hygon": "hcu", "thead": "ppu"}[vendor],
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            PYTHONDONTWRITEBYTECODE="1",
        )
        if vendor == "thead":
            headers = Path(os.environ["TORCH_FL_THEAD_CPYTHON_HEADERS"])
            if not headers.is_dir():
                raise ValueError("The verified T-Head Python headers are missing")
            environment.update(
                _TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS=str(headers.resolve()),
                CC="gcc",
                CXX="g++",
                CFLAGS="-fno-strict-overflow -Wsign-compare -DNDEBUG -g -O3 -Wall",
                LDSHARED="gcc -shared",
            )
        else:
            environment.update(
                LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8", LANGUAGE="en_US.UTF-8"
            )
        for compiler in ("CC", "CXX"):
            command = environment.get(compiler) or sysconfig.get_config_var(compiler)
            if command:
                environment[compiler] = (
                    f"{shlex.quote(compiler_cache)} {command} "
                    f"{shlex.quote(f'-ffile-prefix-map={temporary}=.')}"
                )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("prebuild_native_hosts.py")),
                vendor,
                temporary,
            ],
            env=environment,
            check=True,
        )
        print(
            f"{vendor} CPython prebuild ccache: {json.dumps(cache_stats(environment))}"
        )
    seal_snapshot(directory, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--prebuild-cpython", action="store_true")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if not (args.seal or args.verify or args.prebuild_cpython):
        return build(args.path)
    try:
        if args.prebuild_cpython:
            prebuild_cpython(args.path)
        elif args.seal:
            seal_snapshot(args.path, Path.cwd())
        else:
            verify_snapshot(args.path, Path.cwd())
    except (OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
        print(f"::warning::Native Host cache snapshot unavailable ({error}).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
