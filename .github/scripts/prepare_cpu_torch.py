#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Prefetch original CPU and accelerator release wheels and verify delivery."""

import argparse
import base64
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import urlopen


TRANSIENT_DOWNLOAD_ERROR = re.compile(
    r"\b(?:ConnectTimeoutError|ReadTimeoutError|ConnectionResetError|"
    r"RemoteDisconnected|IncompleteRead)\b|"
    r"Temporary failure in name resolution|"
    r"\b(?:502 Bad Gateway|503 Service Unavailable|504 Gateway Timeout)\b|"
    r"\btoo many (?:502|503|504) error responses\b",
    re.IGNORECASE,
)


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify(directory, version, expected_sha=None, index_url=None, pinned_wheels=()):
    record = json.loads((directory / "cohort.json").read_text())
    if record.get("schema_version") != 1:
        raise ValueError("Unsupported CPU wheelhouse schema")
    actual_version = record["torch_wheel"].split("-", 2)[1]
    if (
        actual_version != version
        if "+" in version
        else actual_version.split("+", 1)[0] != version
    ):
        raise ValueError("CPU wheelhouse version differs from the requested pin")
    if index_url and record["index_url"].rstrip("/") != index_url.rstrip("/"):
        raise ValueError("CPU wheelhouse index differs from the requested pin")
    files = record["files"]
    actual = {p.name for p in directory.glob("*.whl")}
    if set(files) != actual:
        raise ValueError(
            "CPU wheelhouse file set differs from its manifest: "
            f"missing={sorted(set(files) - actual)}, "
            f"unexpected={sorted(actual - set(files))}"
        )
    if record["torch_wheel"] not in files:
        raise ValueError("CPU wheelhouse has no pinned Torch wheel")
    for name, expected in files.items():
        if Path(name).name != name or digest(directory / name) != expected:
            raise ValueError(f"CPU wheelhouse checksum mismatch: {name}")
    if expected_sha and files[record["torch_wheel"]] != expected_sha:
        raise ValueError("CPU Torch wheel differs from the pinned artifact")
    for name, expected in pinned_wheels:
        if files.get(name) != expected:
            raise ValueError(
                f"Published wheel differs from the pinned artifact: {name}"
            )
    return record


def download_wheel(command, requirement):
    # Pip may report a missing version after exhausting its connection retries.
    # Keep the transport diagnostics separately while streaming the CI log.
    with tempfile.TemporaryDirectory(prefix="torch-fl-wheel-download-") as scratch:
        log = Path(scratch) / "pip.log"
        argv = [*command, "--log", str(log), requirement]
        try:
            subprocess.run(argv, check=True)
        except subprocess.CalledProcessError:
            if not log.is_file() or not TRANSIENT_DOWNLOAD_ERROR.search(
                log.read_text(errors="replace")
            ):
                raise
            print(
                f"::warning::Transient network error downloading {requirement}. "
                "Retrying the same pinned requirement once.",
                flush=True,
            )
            time.sleep(5)
            subprocess.run(argv, check=True)


def download(
    directory,
    version,
    python_version,
    index_url,
    torch_wheel,
    sha256,
    release_wheels=(),
):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("CPU wheelhouse output must be empty")
    command = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--only-binary=:all:",
        "--platform",
        "linux_aarch64",
        "--platform",
        "manylinux2014_aarch64",
        "--platform",
        "manylinux_2_28_aarch64",
        "--python-version",
        python_version,
        "--implementation",
        "cp",
        "--abi",
        "cp" + python_version.replace(".", ""),
        "--dest",
        str(directory),
    ]
    download_wheel([*command, "--index-url", index_url], "torch==" + version)
    for distribution, release, index, _wheel, _checksum in release_wheels:
        download_wheel(
            [*command, "--no-deps", "--index-url", index],
            distribution + "===" + release,
        )
    record = {
        "schema_version": 1,
        "index_url": index_url,
        "torch_wheel": torch_wheel,
        "files": {p.name: digest(p) for p in sorted(directory.glob("*.whl"))},
    }
    (directory / "cohort.json").write_text(json.dumps(record, indent=2) + "\n")
    verify(
        directory,
        version,
        sha256,
        index_url,
        [(wheel, checksum) for _, _, _, wheel, checksum in release_wheels],
    )
    return record


class WheelLink(HTMLParser):
    def __init__(self, filename):
        super().__init__()
        self.filename = filename
        self.href = None

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href") if tag == "a" else None
        if href and unquote(urlsplit(href).path.rsplit("/", 1)[-1]) == self.filename:
            self.href = href


def fetch_exact_wheel(index_url, destination):
    name = destination.name.split("-", 1)[0]
    project = re.sub(r"[-_.]+", "-", name).lower()
    index = f"{index_url.rstrip('/')}/{project}/"
    link = WheelLink(destination.name)
    with urlopen(index, timeout=20) as response:
        link.feed(response.read().decode("utf-8"))
        index = response.url
    if link.href is None:
        raise ValueError(
            f"The published wheel is absent from its index: {destination.name}"
        )
    url = urldefrag(urljoin(index, link.href)).url
    if urlsplit(url).scheme != "https":
        raise ValueError(f"Published wheel URL requires HTTPS: {destination.name}")
    print(f"Fetching the exact published wheel {destination.name}", flush=True)
    with urlopen(url, timeout=30) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)


def recover(directory, partial, manifest, manifest_sha, index_url, release_wheels):
    if hashlib.sha256(manifest).hexdigest() != manifest_sha:
        raise ValueError(
            "Recovery manifest differs from the hosted Ascend wheel cohort"
        )
    record = json.loads(manifest)
    if record.get("schema_version") != 1 or record["index_url"] != index_url:
        raise ValueError(
            "Recovery manifest does not describe the requested wheel index"
        )
    directory.mkdir()
    indexes = {wheel: index for _, _, index, wheel, _ in release_wheels}
    for name, checksum in record["files"].items():
        if not name.endswith(".whl") or Path(name).name != name:
            raise ValueError(f"Invalid published wheel filename: {name}")
        source = partial / name
        destination = directory / name
        if source.is_file() and not source.is_symlink():
            shutil.copyfile(source, destination)
            if digest(destination) == checksum:
                print(f"Reusing the complete artifact wheel {name}", flush=True)
                continue
        fetch_exact_wheel(indexes.get(name, index_url), destination)
        if digest(destination) != checksum:
            raise ValueError(f"Recovered wheel differs from the hosted release: {name}")
    (directory / "cohort.json").write_bytes(manifest)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "recover", "verify"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--version")
    parser.add_argument("--index-url", required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--python-version")
    parser.add_argument("--torch-wheel")
    parser.add_argument("--cohort-sha256")
    parser.add_argument("--partial-directory", type=Path)
    parser.add_argument(
        "--release-wheel",
        action="append",
        nargs=5,
        default=[],
        metavar=("DIST", "VERSION", "INDEX", "WHEEL", "SHA256"),
    )
    parser.add_argument(
        "--pinned-wheel",
        action="append",
        nargs=2,
        default=[],
        metavar=("WHEEL", "SHA256"),
    )
    args = parser.parse_args()
    if args.action != "recover" and (not args.version or not args.sha256):
        parser.error("download and verify require --version and --sha256")
    if args.action == "download":
        if not args.python_version or not args.torch_wheel:
            parser.error("download requires --python-version and --torch-wheel")
        record = download(
            args.directory,
            args.version,
            args.python_version,
            args.index_url,
            args.torch_wheel,
            args.sha256,
            args.release_wheel,
        )
    elif args.action == "recover":
        if not args.cohort_sha256 or not args.partial_directory:
            parser.error("recover requires --cohort-sha256 and --partial-directory")
        manifest = base64.b64decode(os.environ["ASCEND_COHORT_MANIFEST"], validate=True)
        record = recover(
            args.directory,
            args.partial_directory,
            manifest,
            args.cohort_sha256,
            args.index_url,
            args.release_wheel,
        )
    else:
        record = verify(
            args.directory, args.version, args.sha256, args.index_url, args.pinned_wheel
        )
    print(
        f"Verified CPU Torch artifact: {record['torch_wheel']} "
        f"({len(record['files'])} published wheels)"
    )


if __name__ == "__main__":
    main()
