# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select published Native Host compiler caches from pushes to main."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

from github_api import GitHub, GitHubError


VENDORS = ("hygon", "thead")


def artifact_name(vendor):
    return f"{vendor}-native-host-main-cache-v2"


def cpu_artifact_name(vendor):
    return f"{vendor}-native-host-cpu-cache-v2"


def runner_repo_api(path):
    # The integration images have Python but do not ship the GitHub CLI.
    root = os.environ["GITHUB_API_URL"].rstrip("/")
    repository = os.environ["GITHUB_REPOSITORY"]
    request = Request(
        f"{root}/repos/{repository}/{path}",
        headers={"Accept": "application/vnd.github+json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    try:
        with urlopen(request, timeout=3) as response:
            return json.load(response)
    except (OSError, ValueError) as error:
        raise GitHubError(f"GitHub artifact lookup failed ({error})") from error


def finalized(artifact):
    return (
        artifact["expired"] is False
        and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
        is not None
    )


def seed_candidates(repo_api, repository_id, current_run, name):
    artifacts = repo_api(f"actions/artifacts?name={name}&per_page=30")["artifacts"]
    candidates = []
    for artifact in artifacts:
        run = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == name
            and finalized(artifact)
            and isinstance(run.get("id"), int)
            and run["id"] > 0
            and run["id"] != current_run
            and run.get("head_branch") == "main"
            and run.get("repository_id") == repository_id
            and run.get("head_repository_id") == repository_id
        ):
            candidates.append(artifact)
    return candidates


def find_seeds(repo_api, repository_id, current_run, platforms):
    candidates = {}
    for vendor in VENDORS:
        if vendor not in platforms:
            continue
        for name in (artifact_name(vendor), cpu_artifact_name(vendor)):
            try:
                entries = seed_candidates(repo_api, repository_id, current_run, name)
            except (GitHubError, KeyError, TypeError, ValueError) as error:
                print(f"::warning::Could not look up {name} ({error}).")
                continue
            if entries:
                candidates.setdefault(vendor, []).extend(entries)
    if not candidates:
        return {}
    runs = repo_api("actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50")[
        "workflow_runs"
    ]
    main_runs = {
        run["id"]: run
        for run in runs
        if run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == ".github/workflows/ci.yml"
        and (run.get("repository") or {}).get("id") == repository_id
        and (run.get("head_repository") or {}).get("id") == repository_id
    }
    # A build may publish its cache while other lanes are still running.
    seeds = {}
    for vendor, entries in candidates.items():
        usable = [
            artifact
            for artifact in entries
            if artifact["workflow_run"]["id"] in main_runs
            and artifact["workflow_run"]["head_sha"]
            == main_runs[artifact["workflow_run"]["id"]]["head_sha"]
        ]
        if usable:
            # An older hardware run can finish after a newer CPU producer. For
            # the same run, prefer the completed wheel build's broader cache.
            latest = max(
                usable,
                key=lambda artifact: (
                    main_runs[artifact["workflow_run"]["id"]]["created_at"],
                    artifact["name"] == artifact_name(vendor),
                    artifact["created_at"],
                    artifact["id"],
                ),
            )
            seeds[vendor] = {
                "run_id": str(latest["workflow_run"]["id"]),
                "name": latest["name"],
            }
    return seeds


def ready_cpu_seed(repo_api, repository_id, run_id, head_sha, vendor):
    name = cpu_artifact_name(vendor)
    artifacts = repo_api(f"actions/runs/{run_id}/artifacts?name={name}&per_page=20")[
        "artifacts"
    ]
    for artifact in artifacts:
        run = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == name
            and finalized(artifact)
            and run.get("id") == run_id
            and run.get("repository_id") == repository_id
            and run.get("head_repository_id") == repository_id
            and run.get("head_branch") == "main"
            and run.get("head_sha") == head_sha
        ):
            return {"run_id": str(run_id), "name": name}
    return None


def write_restore(output, seed):
    if seed:
        output.write(f"restore_run={seed['run_id']}\nrestore_name={seed['name']}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--late-platform", choices=VENDORS)
    modes.add_argument("--ready-cpu", choices=VENDORS)
    args = parser.parse_args(argv)
    try:
        repository_id = int(os.environ["GITHUB_REPOSITORY_ID"])
        current_run = int(os.environ["GITHUB_RUN_ID"])
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            if args.ready_cpu:
                seed = ready_cpu_seed(
                    runner_repo_api,
                    repository_id,
                    current_run,
                    os.environ["GITHUB_SHA"],
                    args.ready_cpu,
                )
                if seed:
                    print(
                        f"Using the {args.ready_cpu} CPU compiler cache from run {current_run}."
                    )
                    write_restore(output, seed)
                return 0
            if args.late_platform:
                repo_api = runner_repo_api
                platforms = [args.late_platform]
            else:
                repo_api = GitHub(os.environ["GITHUB_REPOSITORY"]).repo_api
                platforms = json.loads(os.environ["PLANNED_PLATFORMS"])
            seeds = find_seeds(repo_api, repository_id, current_run, platforms)
            for vendor, seed in seeds.items():
                print(
                    f"Using {seed['name']} for {vendor} from main run {seed['run_id']}."
                )
            if args.late_platform:
                write_restore(output, seeds.get(args.late_platform))
            else:
                output.write(f"seeds={json.dumps(seeds, separators=(',', ':'))}\n")
    except (GitHubError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up the Native Host caches ({error}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
