# Functional CI profiles

This CI verifies installed Torch-FL wheels using the platform configs and
integration manifest.

| Profile | Hardware selection | Tests |
| --- | --- | --- |
| PR | Every configured platform, including the ten required lanes | A common regression suite plus each platform's applicable groups |
| Nightly | Every configured platform, regardless of the diff | All existing applicable groups plus CUDA transfer regressions |
| Weekly | Reserved | Rejected before hardware dispatch until a workload is defined |

The daily nightly runs at 02:00 China Standard Time. A manually requested
nightly requires `platforms=all`. Ordinary push events run the full matrix.
PR acceptance requires the common suite to pass on all ten lanes for the
same revision. Shared lint, source and codegen checks are also required.

`profiles: [nightly]` on a manifest group keeps optional CUDA profiling out of
ordinary PR checks. Groups without that field run in both profiles. The CUDA
FlagGems route regression runs on the NVIDIA vendor lane and requires five
passing cases, including the measured route and correctness cases; its optional
FlagGems device-name probe may skip on versions without that constant.
The ordinary NVIDIA wheel runs portable copy correctness checks. Transfer-free
dtype casts and strided copies are outside the scheduled coverage. The FlagGems
route regression counts `gpu_memcpy` activities independently of display names
and requires a known host-transfer positive control. Runtime platform guards
use build-table IDs such as `cuda`. CI configs use vendor names such as
`nvidia`. Source-only contracts run in the agnostic and codegen checks.

The Hygon per-file unit runner reads those workflows' explicit, unfiltered
pytest file lists with `--exclude-shared-cpu`, so CPU-owned checks are not
repeated on hardware. The manifest retains `test_startup_subprocess.py` and
`test_vendor_libtorch_overlay.py`: they also contain installed-wheel checks
that the CPU environment cannot execute. Filtered pytest selections do not
claim a whole file. Test directories and device-dependent unit files stay in
place; direct invocations without the option still run every matching file.

The Ascend, Hygon, MetaX, and T-Head integration lanes save CMake and Native Host
compiler objects alongside Cython output as platform-specific Actions artifacts
after the Native Host build and preflight pass.
On a first attempt, CI can restore a seed from an earlier push to main.
GitHub-hosted CI selects that producer before dispatching the hardware matrix.
Retries restore their own run's artifact. Fork pull requests publish their
snapshots for retries of the same run.

Every restore checks the image, interpreter ABI, installed dependency versions,
version pins, and the digest of every cached file. Each job builds in a fresh
source tree, and an unavailable or rejected cache leaves the build with an
empty cache directory. Artifacts expire after 14 days.

The build records cache hits and wheel build time in `native-host-cache.json`.
The fresh wheel still goes through preflight, installation, and hardware tests.
For manual cold and warm measurements, set `TORCH_FL_CI_NATIVE_HOST_CACHE=1` when
running `build_native_hosts_ci.sh --build-default`. Use a fresh directory in
`TORCH_FL_CI_NATIVE_HOST_CACHE_DIR` initially and reuse it for the warm build.
Set `TORCH_FL_CI_NATIVE_HOST_CACHE=0` to measure the regular build path.

Hygon enables `FLAGCICD_NATIVE_HOST_DEFAULT` in its integration configuration.
Environment setup provisions the compiler and dependencies. The job checks
device visibility, restores the compiler cache, and builds one Native Host
wheel. The decoupled runtime smoke checks the installed wheel. The full-core
rollback smoke rebundles a private package copy and exercises its ordinary
routing. The runner exposes the verified Native Host installation to
every test group, and the Native Host preparation group checks the installed
wheel against the current plan's receipt. The per-file unit runner links the
source inputs into a working directory where pytest and child interpreters
import the installed package. Build timing is recorded in the
`Build wheel` step and cache report. Apple uses the Metal runtime shipped in
its wheel.

Ascend can also run five independent regression groups in parallel after the
installed-wheel check. Four workers use distinct verified pairs of physical
devices. Torch-FL and AscendCL must agree on the device masks. The FlagGems
runtime and override groups run as separate workers. Portable contracts run
on a third pair, and common regression and Native Host conformance share the
fourth. The vendor operator group uses its file sharder. The other groups run
with the full topology in their original order. CI uses serial group scheduling
when it cannot verify the device pairs.

MetaX provisions its pinned FlagTree and FlagGems dependencies during setup.
The integration job builds and installs one default Native Host wheel. It
checks the installed build record, all FlagGems entry points referenced from
the generated dispatchers, and the unchanged CPU Torch libraries before
running the full integration plan.

T-Head also builds and installs one Native Host wheel before the test groups.
Dependency setup can run without a PPU device or an in-place build. The
hardware job checks device visibility and restores the compiler cache before
building. It verifies the installed FlagTree and FlagGems runtime before the
existing test groups run against that package.

T-Head can start the profiler contract after the startup checks and wheel
receipt verification. The runner first verifies the profiler and regression
masks against the physical PCI addresses returned by the PPU runtime and
checks that Torch-FL sees the same device counts. The startup groups retain
the full device topology. The profiler gets a private working directory and
caches. The same test groups run serially when mask verification fails or the
selection differs from the full plan.

Ascend can prepare generated CPython hosts on a hosted ARM64 runner while
the hardware jobs queue. On a main push, the optional job uses the pinned
Ascend image's compiler and Python layers and publishes a verified Cython and
ccache snapshot. Ascend CI compiles these generated Cython modules without
DWARF debug information to keep the cache transfer small. The hardware job can
restore a ready snapshot before building the wheel. A missing or incompatible
snapshot leaves the normal build path available, and hardware assignment
never waits for the CPU job.

Ascend provisions its build dependencies, restores a compiler snapshot when one
is available, and builds and preflights the default Native Host wheel before
testing. The vendor operator group uses the original pytest selection. It runs
on four disjoint two-device workers when the CANN runtime verifies each mask.
The workers preserve the collected node IDs and share the job's CANN compiler
cache. If the masks cannot be verified, the original serial group runs.

CPU Torch installation may choose a faster mirror. If that installation fails,
the existing retry helper falls back to the pinned primary index with the same
version and options. An explicitly empty `TORCH_FL_CPU_TORCH_MIRROR_INDEX_URL`
disables mirror selection; a failed primary install remains a failure.

Ascend checks an optional runner-local copy of the published wheelhouse
against the hosted manifest checksum and every wheel hash. Each job installs
from its own verified copy. An absent or invalid copy uses the range download.
A successful main push can seed the runner cache for later jobs.

Platform jobs run in parallel. Within each job, groups run in manifest order
by default. Hygon uses an audited schedule when the runner verifies eight
distinct devices and the configured groups match the plan. Startup contracts
that need the device topology keep full visibility. The first regression
groups use separate masks with up to two devices per worker. The two FlagGems
groups then run together on disjoint masks when eight FlagGems workers are
configured. The main operator group uses three devices and the Python
override group uses five. The SDPA route checks and its independent off-switch
case run on separate devices. The multinomial case retains visibility of
the main group's assigned devices so it can exercise the second device.

Once wheel preflight, the isolated install, installed-package preflight and
the wheel record complete, the common, eager and native host regression groups
run on disjoint masks. Common splits transfer, reductions and the remaining
files into three workers. The sharded runs verify the complete collection
against the worker reports. A worker failure stops concurrent groups.
Group records retain manifest order, actual start and end times, and the
assigned masks. Update the audited schedule when a new case requires more
devices or changes a group's topology assumptions.

When the Hygon plan or runner cannot use this schedule, groups run in
manifest order on the installed Native Host wheel. FlagGems sharding can use
up to eight verified devices. Hygon diagnostics using the ordinary wheel can
overlap the separate Native Host build with their integration groups.

Commands have a 30-minute default deadline, overridable with
`FLAGCICD_CASE_TIMEOUT`. Timeout and cancellation kill the command's process
group. A dedicated Linux child subreaper also retains workers that detach and
outlive their launcher, so they remain reachable for cleanup. Other POSIX hosts
retain process-group cleanup. The output reader shares the command deadline
instead of blocking on an inherited pipe. `groups.json` retains failed and
unstarted groups. Pytest reports retain
selected node ids, skips and failures. Missing sessions, missing selected test
results, incomplete execution or an entirely skipped run cannot pass the
functional evidence check. Existing documented vendor teardown handling stays
explicit in the runner and does not excuse failed assertions.

Hardware identity is retained with the test artifacts for diagnosis. An unknown
SDK label alone does not reject functional tests. The existing platform
preflight still checks the actual device and runtime requirements.

CUDA functional CI keeps FlagCX communication optional through `cuda-comm`.
It does not run a global `pip check` or claim collective-communication support.
Other platforms retain their existing dependency setup.

The wheel-build and publishing workflows use the same platform names as
functional CI.
