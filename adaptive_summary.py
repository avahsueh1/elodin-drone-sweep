"""Summarize 128-trial batches for the motor 1 comparison."""

import csv
import json
from pathlib import Path
from statistics import median

from landing import LIMITS


def metrics(rows):
    hits = [r for r in rows if r["outcome"] == "contact"]
    spins = sorted(float(r["spin_dps"]) for r in hits)
    assert all(
        r["passed"] == "False"
        or (r in hits and r["approach"] == "True" and float(r["spin_dps"]) < 90)
        for r in rows
    )
    return {
        "n": len(rows),
        "contacts": len(hits),
        "five": sum(r["passed"] == "True" for r in rows),
        "four": sum(r["approach"] == "True" for r in rows),
        "below": sum(s < 90 for s in spins),
        "median": [
            round(median(float(r[k]) for r in hits), 5) if hits else None
            for k in [*LIMITS, "transverse_dps"]
        ],
        "peak": round(median(float(r["peak_tilt_deg"]) for r in rows), 3),
        "miss": [
            sum(
                float(r[k]) >= lim if k == "spin_dps" else not (0 <= float(r[k]) <= lim)
                for r in hits
            )
            for k, lim in LIMITS.items()
        ],
        "steps": [sum(int(r["plan_steps"]) == n for r in rows) for n in (0, 71, 75)],
        "spin": [round(s, 4) for s in spins],
    }


def group(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = sorted({int(r["seed"]) for r in rows})
    out = {}
    for seed in [None, *seeds]:
        g = [r for r in rows if seed is None or int(r["seed"]) == seed]
        a, b = [[r for r in g if r["mode"] == m] for m in ["baseline", "adaptive"]]
        assert len(a) == len(b) == (128 if seed else len(seeds) * 128)
        assert len({(r["seed"], r["trial"]) for r in a}) == len(a)
        assert all(
            (x["seed"], x["trial"], x["alarm_s"])
            == (y["seed"], y["trial"], y["alarm_s"])
            for x, y in zip(a, b)
        )
        out[str(seed) if seed else "all"] = [metrics(a), metrics(b)]
    return out


if __name__ == "__main__":
    root = Path("results/adaptive-motor-1")
    output = {
        "original": group(root / "trials.csv"),
        "fresh": group(root / "holdout" / "trials.csv"),
    }
    (root / "summary.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")
