"""Select CI jobs from the files in GitHub's actual PR merge tree."""

import json
import os
import re
import subprocess


ALL = {"native", "python", "benchmarks", "lean"}


def jobs_for(paths):
    jobs = set()
    for path in paths:
        if path == "python/sklearn_rust/__init__.py":
            # cargo xtask catalog checks the binding exports.
            return ALL
        if re.fullmatch(r"python/sklearn_rust/\w+\.py|tests/test_\w+\.py", path):
            jobs.add("python")
        else:
            return ALL
    return jobs or ALL


def plan():
    if os.environ["GITHUB_EVENT_NAME"] != "pull_request":
        return ALL
    with open(os.environ["GITHUB_EVENT_PATH"]) as event:
        pr = json.load(event)["pull_request"]
    try:
        # A depth-two checkout includes both parents. Check them before
        # narrowing the suite, including on a re-run after the base moved.
        parents = subprocess.check_output(["git", "rev-parse", "HEAD^1", "HEAD^2"])
        if parents.decode().split() != [pr["base"]["sha"], pr["head"]["sha"]]:
            return ALL
        # Treat moves as deletion + addition, and never interpret file names
        # as shell commands, line breaks or workflow output directives.
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD", "--"]
        )
    except subprocess.CalledProcessError:
        return ALL
    return jobs_for(os.fsdecode(diff).removesuffix("\0").split("\0"))


if __name__ == "__main__":
    print("jobs=" + json.dumps(sorted(plan())))
