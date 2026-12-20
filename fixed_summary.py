"""Summarize the paired trial log, including early stops in denominators."""

import csv
import json
from pathlib import Path
from statistics import median

from landing import LIMITS


def summarize(rows):
    hits = [r for r in rows if r["outcome"] == "contact"]

    def med(key, subset):
        return round(median(float(r[key]) for r in subset), 3) if subset else None

    return {
        "n": len(rows),
        "hits": len(hits),
        "passed": sum(r["passed"] == "True" for r in rows),
        "approach": sum(r["approach"] == "True" for r in rows),
        "tiltStops": sum(r["outcome"] == "tilt" for r in rows),
        "timeout": sum(r["outcome"] == "timeout" for r in rows),
        "peak": med("peak_tilt_deg", rows),
        "rollPitch": med("transverse_dps", hits),
        "median": [med(k, hits) for k in LIMITS],
        "miss": [
            sum(
                float(r[k]) >= lim if k == "spin_dps" else not 0 <= float(r[k]) <= lim
                for r in hits
            )
            for k, lim in LIMITS.items()
        ],
    }


def main():
    folder = Path("results/fixed-frame-control")
    with (folder / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = sorted({int(r["seed"]) for r in rows})
    data = {"seeds": seeds}
    for mode in ("flare", "replay", "feedback"):
        group = [r for r in rows if r["mode"] == mode]
        by_motor = [[r for r in group if int(r["motor"]) == m] for m in range(1, 5)]
        cells = [
            [summarize([r for r in g if int(r["seed"]) == s]) for s in seeds]
            for g in by_motor
        ]
        assert all(c["n"] == 128 for row in cells for c in row)
        data[mode] = {
            **summarize(group),
            "motors": [summarize(g) for g in by_motor],
            "matrix": [[c["passed"] for c in row] for row in cells],
            "sets": sum(c["passed"] >= 122 for row in cells for c in row),
        }
    (folder / "summary.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
