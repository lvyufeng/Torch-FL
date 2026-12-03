# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify the published T-Head profiler compiler on a CPU runner."""

import argparse
import ast
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import tarfile
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from thead_profiler_cache import restore_profiler_cache, save_profiler_cache


REGISTRY = "https://harbor.baai.ac.cn"
REPOSITORY = "flagos-dev/pytorch-plugin-fl"
IMAGE = "c61fa9b82e2909b49d485688688d6c95779b0f0eb3e1cb8e9d76e3c49abadb9c"
LAYER = "97204739b6589f9d70ff54d5d5252eb355ecd8508dc931e63b35d42a228fa1ae"
TOOLS = {
    "usr/local/PPU_SDK/bin/ppu-llc": "2c10712b5937ea3a44d7b40d3285af5b211a8175e80d42b1c7c8186614c4bb8a",
    "usr/local/PPU_SDK/bin/llvm-irformatter": "710b0e0a8b970cc97bf6e2c3821bd8c001470716a01e6a0fd507b9a6b4cc152b",
}


def fetch_tools(state):
    start = monotonic()
    query = urlencode(
        {"service": "harbor-registry", "scope": f"repository:{REPOSITORY}:pull"}
    )
    with urlopen(f"{REGISTRY}/service/token?{query}", timeout=15) as response:
        token = json.load(response)["token"]

    def get(path):
        request = Request(
            f"{REGISTRY}/v2/{REPOSITORY}/{path}",
            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        return urlopen(request, timeout=60)

    with get(f"manifests/sha256:{IMAGE}") as response:
        manifest = response.read()
    assert sha256(manifest).hexdigest() == IMAGE
    assert json.loads(manifest)["layers"][9]["digest"] == f"sha256:{LAYER}"
    destination = state / "sdk" / "bin"
    destination.mkdir(parents=True)
    remaining = dict(TOOLS)
    with get(f"blobs/sha256:{LAYER}") as response, tarfile.open(
        fileobj=response, mode="r|gz", bufsize=1024 * 1024
    ) as layer:
        for member in layer:
            name = member.name.removeprefix("./")
            if name not in remaining:
                continue
            if not member.isfile():
                raise ValueError(f"Expected a compiler file at {name}")
            path = destination / Path(name).name
            with layer.extractfile(member) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)
            with path.open("rb") as tool:
                assert file_digest(tool, "sha256").hexdigest() == remaining.pop(name)
            path.chmod(0o755)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"Missing compiler tools {sorted(remaining)}")
    print(f"Verified both stock-image compiler tools in {monotonic() - start:.3f}s.")


def profile_size():
    source = Path("tests/integration/profiler_support.py")
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PROFILER_MM_SIZE"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Could not read the profiler's matrix size")


def identify_compiler_tools(compiler):
    version = compiler.get_ppu_llc_version()
    portable = []
    for line in version.splitlines():
        if line.strip().startswith("Host CPU:"):
            print(f"Local compiler report {line.strip()}", flush=True)
        else:
            portable.append(line)
    for tool in (compiler.get_ppu_llc(), compiler.get_irformatter()):
        with Path(tool).open("rb") as executable:
            portable.append(file_digest(executable, "sha256").hexdigest())
    identity = "\n".join(portable) + "\n"
    compiler.get_ppu_llc_version = lambda: identity


def run_profiler(phase, state):
    cache = state / phase
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    os.environ["XDG_CACHE_HOME"] = str(state / f"xdg-{phase}")
    import importlib.metadata
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.ppu import compiler
    from triton.compiler.compiler import make_backend
    from triton.runtime import driver
    from precompile_thead_profiler import precompile_matmul

    target = GPUTarget("cuda", 80, 32)

    class OfflineCompiler:
        def get_current_device(self):
            return 0

        def get_current_stream(self, device):
            assert device == 0
            return 0

        def get_current_target(self):
            return target

    driver.set_active(OfflineCompiler())
    identify_compiler_tools(compiler)
    cohort = {
        "compiler": make_backend(target).hash(),
        "target": [target.backend, target.arch, target.warp_size],
        "size": profile_size(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "flagtree", "flag-gems")
        },
    }
    portable = state / "portable"
    if phase == "warm":
        assert restore_profiler_cache(portable, cache, cohort) == 22
    hits = []
    triton.knobs.compilation.listener = lambda **event: hits.append(event["cache_hit"])
    precompile_matmul(cohort["size"])
    if phase == "cold":
        assert hits == [False] * 22
        assert save_profiler_cache(cache, portable, cohort) == 22
    else:
        assert hits == [True] * 22
    print(json.dumps({"phase": phase, "hits": sum(hits), "misses": hits.count(False)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tools", "cold", "warm"))
    parser.add_argument("state", type=Path)
    args = parser.parse_args()
    if args.phase == "tools":
        fetch_tools(args.state)
    else:
        run_profiler(args.phase, args.state)
