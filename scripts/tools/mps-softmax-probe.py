import argparse
import json
import statistics
import time

import torch
import torch_fl  # noqa: F401


def verify_native(values):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        torch.softmax(values, dim=-1)
        torch.flagos.synchronize()
    names = [event.name for event in profile.events()]
    assert names.count("aten::_softmax") == 1, names
    assert "aten::_to_copy" not in names, names
    print(f"GPU profile {values.dtype}: one softmax and no copy", flush=True)


def measure(values, revision):
    iterations = 100
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        for _ in range(iterations):
            torch.softmax(values, dim=-1)
        torch.flagos.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / iterations)
    print(
        json.dumps(
            {
                "revision": revision,
                "dtype": str(values.dtype),
                "shape": list(values.shape),
                "median_ms": statistics.median(samples),
                "samples_ms": samples,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("flagos:0")
    generator = torch.Generator(device="cpu").manual_seed(805)
    assert torch.flagos.device_count() > 0
    shapes = ((1, 32, 2048), (8, 512, 512), (32, 1024))
    with torch.inference_mode():
        for shape in shapes[:1] if args.profile_only else shapes:
            for dtype in (torch.float32, torch.float16):
                values = torch.randn(shape, generator=generator, dtype=dtype).to(device)
                for _ in range(30):
                    torch.softmax(values, dim=-1)
                torch.flagos.synchronize()
                if args.profile_only:
                    verify_native(values)
                    nonfinite = torch.tensor(
                        [[float("inf"), 1.0, 2.0], [float("-inf"), 0.0, 1.0]],
                        dtype=dtype,
                    ).to(device)
                    torch.softmax(nonfinite, dim=-1)
                    torch.flagos.synchronize()
                    verify_native(nonfinite)
                else:
                    measure(values, args.revision)


if __name__ == "__main__":
    main()
