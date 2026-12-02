# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select published Native Host compiler caches from pushes to main."""

import json
import os
from pathlib import Path
import sys

from github_api import GitHub, GitHubError


VENDORS = ("ascend", "hygon", "thead")


def seed_candidates(github, repository_id, current_run, vendor):
    name = f"{vendor}-native-host-main-cache-v2"
    artifacts = github.repo_api(f"actions/artifacts?name={name}&per_page=30")[
        "artifacts"
    ]
    candidates = []
    for artifact in artifacts:
        run = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == name
            and artifact["expired"] is False
            and isinstance(run.get("id"), int)
            and run["id"] > 0
            and run["id"] != current_run
            and run.get("head_branch") == "main"
            and run.get("repository_id") == repository_id
            and run.get("head_repository_id") == repository_id
        ):
            candidates.append(artifact)
    return candidates


def find_seeds(github, repository_id, current_run, platforms):
    candidates = {}
    for vendor in VENDORS:
        if vendor not in platforms:
            continue
        try:
            entries = seed_candidates(github, repository_id, current_run, vendor)
        except (GitHubError, KeyError, TypeError, ValueError) as error:
            print(f"::warning::Could not look up the main {vendor} cache ({error}).")
            continue
        if entries:
            candidates[vendor] = entries
    if not candidates:
        return {}
    runs = github.repo_api(
        "actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50"
    )["workflow_runs"]
    main_shas = {
        run["id"]: run["head_sha"]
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
            if artifact["workflow_run"]["id"] in main_shas
            and artifact["workflow_run"]["head_sha"]
            == main_shas[artifact["workflow_run"]["id"]]
        ]
        if usable:
            latest = max(
                usable, key=lambda artifact: (artifact["created_at"], artifact["id"])
            )
            seeds[vendor] = str(latest["workflow_run"]["id"])
    return seeds


def main():
    try:
        seeds = find_seeds(
            GitHub(os.environ["GITHUB_REPOSITORY"]),
            int(os.environ["GITHUB_REPOSITORY_ID"]),
            int(os.environ["GITHUB_RUN_ID"]),
            json.loads(os.environ["PLANNED_PLATFORMS"]),
        )
    except (GitHubError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up the main Native Host caches ({error}).")
        return 0
    for vendor, run in seeds.items():
        print(f"Using the {vendor} Native Host compiler cache from main run {run}.")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"seed_runs={json.dumps(seeds, separators=(',', ':'))}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
