"""Audit paired continuous-replanning CSV files and build plot data."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from continuous_motor import MODES
from landing import LIMITS


def passed(r):
    return (
        r["outcome"] == "contact"
        and bool(r["alarm_s"])
        and all(
            0 <= float(r[k]) < limit if k == "spin_dps" else 0 <= float(r[k]) <= limit
            for k, limit in LIMITS.items()
        )
    )


def summarize(rows):
    hits = [r for r in rows if r["outcome"] == "contact"]
    assert all(passed(r) == (r["passed"] == "True") for r in rows)
    assert all(int(r["motor"]) == 1 and r["mode"] in MODES for r in rows)
    return {
        "n": len(rows),
        "contact": len(hits),
        "five": sum(passed(r) for r in rows),
        "four": sum(r["approach"] == "True" for r in rows),
        "median": [
            round(median(float(r[k]) for r in hits), 5) if hits else None
            for k in [*LIMITS, "transverse_dps"]
        ],
        "peak": round(median(float(r["peak_tilt_deg"]) for r in rows), 4),
        "miss": [
            sum(
                float(r[k]) >= limit
                if k == "spin_dps"
                else not 0 <= float(r[k]) <= limit
                for r in hits
            )
            for k, limit in LIMITS.items()
        ],
        "fallback": sum(int(r["plan_steps"]) == 0 for r in rows),
        "updates": median(int(r["updates"]) for r in rows),
        "changed": sum(float(r["variation"]) > 0 for r in rows),
    }


def audit(rows):
    groups = {}
    for mode in MODES:
        g = sorted(
            (r for r in rows if r["mode"] == mode), key=lambda r: int(r["trial"])
        )
        assert [int(r["trial"]) for r in g] == list(range(128))
        groups[mode] = g
    assert len(rows) == 4 * 128
    for a, b in zip(MODES[::2], MODES[1::2]):
        for old, new in zip(groups[a], groups[b]):
            assert (
                old["alarm_s"] == new["alarm_s"]
                and old["plan_steps"] == new["plan_steps"]
            )
            assert int(old["updates"]) == 0
            assert int(new["updates"]) == max(0, (int(new["plan_steps"]) - 1) // 3)
    return [summarize(groups[m]) for m in MODES]


def compile_results(paths):
    rows = []
    for path in paths:
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    seeds = list(dict.fromkeys(r["seed"] for r in rows))
    data = {s: audit([r for r in rows if r["seed"] == s]) for s in seeds}
    data["all"] = [summarize([r for r in rows if r["mode"] == m]) for m in MODES]
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument(
        "--out", type=Path, default=Path("results/continuous-motor-1/summary.json")
    )
    args = ap.parse_args()
    data = compile_results(args.inputs)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    for label, group in data.items():
        print(label, [g["five"] for g in group])
