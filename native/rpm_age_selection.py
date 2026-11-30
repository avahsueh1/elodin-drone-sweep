"""Select the age horizon using development data only."""

import hashlib
import itertools
import json
from pathlib import Path

PROFILES = [
    "immediate",
    "delay30",
    "delay100",
    "loss20",
    "burst200",
    "delay100_burst200",
]
POLICIES = ["baseline", "age10", "age30", "age100"]


def choose(rows):
    fields = ["profile", "strength", "motor_start", "sign", "mixer", "trial"]

    def key(r):
        return tuple(r[k] for k in fields)

    baseline = {key(r): r for r in rows if r["policy"] == "baseline"}
    candidates = []
    for policy in POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        assert len(group) == len(baseline) == 1728
        harmed = sum(baseline[key(r)]["passed"] and not r["passed"] for r in group)
        failures = sum(not r["passed"] for r in group)
        candidates.append(
            {
                "policy": policy,
                "failures": failures,
                "new_failures": harmed,
                "objective": failures + 2 * harmed,
                "worst_height_error": max(r["peak_height_error"] for r in group),
            }
        )
    best = min(
        candidates,
        key=lambda r: (
            r["objective"],
            r["worst_height_error"],
            POLICIES.index(r["policy"]),
        ),
    )
    assert (
        best["policy"] != "baseline" and best["failures"] < candidates[0]["failures"]
    ), "No development improvement; evaluation blocked"
    return best["policy"], candidates


def select(root):
    rows, commits, input_hashes = [], set(), set()
    for profile, strength in itertools.product(PROFILES, [0.8, 1.0, 1.2]):
        folder = root / "development" / profile / f"strength-{strength:g}"
        meta = json.loads((folder / "metadata.json").read_text())
        assert meta["seed"] == 20261215 and meta["n"] == 12
        assert meta["stage"] == "development" and meta["selection_sha256"] is None
        assert meta["policies"] == POLICIES
        for name, digest in meta["hashes"].items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
        records = json.loads((folder / "flights.json").read_text())
        fields = ["policy", "motor_start", "sign", "mixer", "trial"]
        expected = set(
            itertools.product(
                POLICIES, ["stopped", "hover"], [-1, 1], ["before", "after"], range(12)
            )
        )
        assert (
            len(records) == len(expected)
            and {tuple(r[k] for k in fields) for r in records} == expected
        )
        assert all(
            r["profile"] == profile and r["strength"] == strength for r in records
        )
        rows += records
        commits.add(meta["code_commit"])
        input_hashes.add(meta["hashes"]["inputs.npz"])
    assert len(commits) == len(input_hashes) == 1
    policy, candidates = choose(rows)
    result = {
        "policy": policy,
        "candidates": candidates,
        "code_commit": commits.pop(),
        "development_seed": 20261215,
    }
    (root / "selected.json").write_text(
        json.dumps(result, indent=2) + "\n", newline="\n"
    )
    print("FROZEN SELECTION", json.dumps(result), flush=True)


if __name__ == "__main__":
    select(Path("results/rpm-age"))
