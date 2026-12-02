# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select published Native Host compiler caches from pushes to main."""

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from github_api import GitHub, GitHubError


VENDORS = ("hygon", "thead")


def artifact_name(vendor):
    return f"{vendor}-native-host-main-cache-v2"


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


def seed_candidates(repo_api, repository_id, current_run, vendor):
    name = artifact_name(vendor)
    artifacts = repo_api(f"actions/artifacts?name={name}&per_page=30")["artifacts"]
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


def find_seeds(repo_api, repository_id, current_run, platforms):
    candidates = {}
    for vendor in VENDORS:
        if vendor not in platforms:
            continue
        try:
            entries = seed_candidates(repo_api, repository_id, current_run, vendor)
        except (GitHubError, KeyError, TypeError, ValueError) as error:
            print(f"::warning::Could not look up the main {vendor} cache ({error}).")
            continue
        if entries:
            candidates[vendor] = entries
    if not candidates:
        return {}
    runs = repo_api("actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50")[
        "workflow_runs"
    ]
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--late-platform", choices=VENDORS)
    args = parser.parse_args(argv)
    try:
        if args.late_platform:
            repo_api = runner_repo_api
            platforms = [args.late_platform]
        else:
            repo_api = GitHub(os.environ["GITHUB_REPOSITORY"]).repo_api
            platforms = json.loads(os.environ["PLANNED_PLATFORMS"])
        seeds = find_seeds(
            repo_api,
            int(os.environ["GITHUB_REPOSITORY_ID"]),
            int(os.environ["GITHUB_RUN_ID"]),
            platforms,
        )
    except (GitHubError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up the main Native Host caches ({error}).")
        return 0
    for vendor, run in seeds.items():
        print(f"Using the {vendor} Native Host compiler cache from main run {run}.")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        if args.late_platform:
            if args.late_platform in seeds:
                output.write(f"restore_run={seeds[args.late_platform]}\n")
                output.write(f"restore_name={artifact_name(args.late_platform)}\n")
        else:
            output.write(f"seed_runs={json.dumps(seeds, separators=(',', ':'))}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
