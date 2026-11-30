"""Deterministic development-only selection with a no-new-failures gate."""

import hashlib
import json
from pathlib import Path


def select(root):
    rows = []
    commits = set()
    input_hashes = set()
    for strength in [0.8, 1.0, 1.2]:
        p = root / "development" / f"strength-{strength:g}"
        m = json.loads((p / "metadata.json").read_text())
        assert (
            m["stage"] == "development"
            and m["seed"] == 20261212
            and m["n"] == 12
            and m["gains"] == [0.0, 2.0, 4.0, 8.0]
        )
        for name, h in m["hashes"].items():
            assert hashlib.sha256((p / name).read_bytes()).hexdigest() == h
        r = json.loads((p / "flights.json").read_text())
        assert len(r) == 768
        rows += r
        commits.add(m["code_commit"])
        input_hashes.add(m["hashes"]["inputs.npz"])
    assert len(commits) == len(input_hashes) == 1
    keys = ["strength", "rpm_noise", "motor_start", "sign", "mixer", "trial"]
    base = {tuple(r[k] for k in keys): r for r in rows if r["gain"] == 0}
    candidates = []
    for gain in [0.0, 2.0, 4.0, 8.0]:
        g = [r for r in rows if r["gain"] == gain]
        assert len(g) == len(base) == 576
        harmed = sum(
            base[tuple(r[k] for k in keys)]["passed"] and not r["passed"] for r in g
        )
        candidates.append(
            dict(
                gain=gain,
                harmed=harmed,
                failures=sum(not r["passed"] for r in g),
                worst_height_error=max(r["peak_height_error"] for r in g),
            )
        )
    best = min(
        (r for r in candidates if r["harmed"] == 0),
        key=lambda r: (r["failures"], r["worst_height_error"], r["gain"]),
    )
    assert best["gain"] != 0 and best["failures"] < candidates[0]["failures"], (
        "No eligible improvement; evaluation blocked"
    )
    result = dict(
        gain=best["gain"],
        candidates=candidates,
        code_commit=next(iter(commits)),
        development_seed=20261212,
    )
    (root / "selected.json").write_text(
        json.dumps(result, indent=2) + "\n", newline="\n"
    )
    print("FROZEN SELECTION", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    select(Path("results/startup-recovery"))
