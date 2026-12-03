# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select Native Host compiler caches from main or the current PR run."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen


VENDORS = ("ascend", "hygon", "thead")
ASCEND_CPU_CACHE = "ascend-native-host-cpu-cache-v2"
ASCEND_PR_CPU_CACHE_PREFIX = "ascend-native-host-pr-cpu-cache-v2-"


def seed_candidates(repo_api, repository_id, current_run, name, *, allow_current=False):
    artifacts = repo_api(f"actions/artifacts?name={name}&per_page=30")["artifacts"]
    candidates = []
    for artifact in artifacts:
        run = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == name
            and artifact["expired"] is False
            and isinstance(run.get("id"), int)
            and run["id"] > 0
            and (allow_current or run["id"] != current_run)
            and run.get("head_branch") == "main"
            and run.get("repository_id") == repository_id
            and run.get("head_repository_id") == repository_id
        ):
            candidates.append(artifact)
    return candidates


def trusted_main_shas(repo_api, repository_id):
    runs = repo_api("actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50")[
        "workflow_runs"
    ]
    return {
        run["id"]: run["head_sha"]
        for run in runs
        if run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == ".github/workflows/ci.yml"
        and (run.get("repository") or {}).get("id") == repository_id
        and (run.get("head_repository") or {}).get("id") == repository_id
    }


def find_seeds(github, repository_id, current_run, platforms):
    from github_api import GitHubError

    candidates = {}
    for vendor in VENDORS:
        if vendor not in platforms:
            continue
        try:
            entries = seed_candidates(
                github.repo_api,
                repository_id,
                current_run,
                f"{vendor}-native-host-main-cache-v2",
            )
        except (GitHubError, KeyError, TypeError, ValueError) as error:
            print(f"::warning::Could not look up the main {vendor} cache ({error}).")
            continue
        if entries:
            candidates[vendor] = entries
    if not candidates:
        return {}
    main_shas = trusted_main_shas(github.repo_api, repository_id)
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


def find_ascend_cpu_seed(repo_api, repository_id, current_run, *, allow_current):
    candidates = seed_candidates(
        repo_api,
        repository_id,
        current_run,
        ASCEND_CPU_CACHE,
        allow_current=allow_current,
    )
    if not candidates:
        return None
    trusted = trusted_main_shas(repo_api, repository_id)
    matches = [
        artifact
        for artifact in candidates
        if re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
        and artifact["workflow_run"]["id"] in trusted
        and artifact["workflow_run"]["head_sha"]
        == trusted[artifact["workflow_run"]["id"]]
    ]
    if not matches:
        return None
    newest = max(
        matches,
        key=lambda artifact: (
            artifact["workflow_run"]["id"] == current_run,
            artifact["created_at"],
            artifact["id"],
        ),
    )
    return newest["workflow_run"]["id"]


def find_ascend_pr_cpu_seed(repo_api, repository_id, run_id, source_sha, head_sha):
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (source_sha, head_sha)):
        return None
    name = ASCEND_PR_CPU_CACHE_PREFIX + source_sha
    result = repo_api(f"actions/runs/{run_id}/artifacts?name={name}&per_page=30")
    for artifact in result["artifacts"]:
        run = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == name
            and artifact["expired"] is False
            and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
            and run.get("id") == run_id
            and run.get("repository_id") == repository_id
            # GitHub reports the PR head here. The artifact name binds the
            # synthetic merge commit checked out by both jobs.
            and run.get("head_sha") == head_sha
        ):
            return name
    return None


def runner_repo_api(path):
    # The Ascend CI image ships Python and has no GitHub CLI.
    root = os.environ["GITHUB_API_URL"].rstrip("/")
    repository = os.environ["GITHUB_REPOSITORY"]
    request = Request(
        f"{root}/repos/{repository}/{path}",
        headers={"Accept": "application/vnd.github+json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def write_ascend_cpu_seed():
    name = None
    source = "pr-cpu"
    try:
        repository_id = int(os.environ["GITHUB_REPOSITORY_ID"])
        run = int(os.environ["GITHUB_RUN_ID"])
        if pr_sha := os.environ.get("CURRENT_PR_SOURCE_SHA"):
            name = find_ascend_pr_cpu_seed(
                runner_repo_api,
                repository_id,
                run,
                pr_sha,
                os.environ.get("CURRENT_PR_HEAD_SHA", ""),
            )
        if name is None and os.environ.get("MAIN_CACHE_AVAILABLE") != "true":
            run = find_ascend_cpu_seed(
                runner_repo_api,
                repository_id,
                run,
                allow_current=os.environ.get("MAIN_PRODUCER") == "true",
            )
            if run is not None:
                name = ASCEND_CPU_CACHE
                source = "cpu"
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up the Ascend CPU compiler cache ({error}).")
        return
    if name is not None:
        print(f"Using Ascend Native Host cache {name} from run {run}.")
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            output.write(
                f"restore_run={run}\nrestore_name={name}\nrestore_source={source}\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascend-cpu", action="store_true")
    args = parser.parse_args()
    if args.ascend_cpu:
        write_ascend_cpu_seed()
        return 0

    from github_api import GitHub, GitHubError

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
