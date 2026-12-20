"""Summarize every flight. Score exact 100 Hz contacts before rounding."""

import csv
import json
from pathlib import Path

import numpy as np

from landing import LIMITS
from rotors_only import PROFILES


def summarize(folder):
    with (folder / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    archive = np.load(folder / "tracks.npz")
    seeds = archive["seed"].tolist()
    report = {}
    for j, mode in enumerate(PROFILES):
        batch = [x for x in rows if x["mode"] == mode]
        hits = [x for x in batch if x["outcome"] == "contact"]
        passes = [x for x in batch if x["passed"] == "True"]
        groups = [
            [
                sum(int(x["seed"]) == seed and int(x["motor"]) == m for x in passes)
                for m in range(1, 5)
            ]
            for seed in seeds
        ]
        assert sum(map(sum, groups)) == len(passes)
        medians = {}
        counts = {}
        for k, v in LIMITS.items():
            data = np.asarray([float(x[k]) for x in hits])
            medians[k] = round(float(np.median(data)), 4) if hits else None
            counts[k] = int(
                np.count_nonzero(
                    (data >= 0) & ((data < v) if k == "spin_dps" else (data <= v))
                )
            )
        examples = []
        for m in range(4):
            row = next(
                x for x in batch if x["trial"] == "0" and int(x["motor"]) == m + 1
            )
            stop = round(float(row["end_s"]) * 100) // 10
            series = abs(np.degrees(archive["rates"][:stop, j * 4 + m]))
            examples.append([row["outcome"], series[79:].round(2).tolist()])
        group_size = len(batch) // (4 * len(seeds))
        report[mode] = {
            "total": len(batch),
            "shift_cm": round(100 * (PROFILES[mode][0] or 0)),
            "tilt_stop": sum(x["outcome"] == "tilt" for x in batch),
            "max_spin": max(
                (round(float(x["spin_dps"]), 2) for x in hits), default=None
            ),
            "contact": len(hits),
            "passes": len(passes),
            "groups": groups,
            "size": group_size,
            "counts": counts,
            "medians": medians,
            "examples": examples,
        }
        print(mode, len(passes), len(hits), groups)
        print(counts, medians)
    return report


if __name__ == "__main__":
    folder = Path("results/rotors-only")
    (folder / "summary.json").write_text(
        json.dumps(summarize(folder), separators=(",", ":")) + "\n"
    )
