"""Export the portfolio data, with per-rotor aggregates and fixed trial 0."""

import csv
import json
from pathlib import Path

import numpy as np

from landing import LIMITS, MODES


def summarize(folder):
    with (folder / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    archive = np.load(folder / "tracks.npz")
    tracks, history = archive["tracks"], archive["history"]
    assert tracks.shape[1] == len(rows) == history.shape[1]
    report = {}
    for mode in MODES:
        report[mode] = []
        for motor in range(5):
            indexes = [
                i
                for i, r in enumerate(rows)
                if r["mode"] == mode and (motor == 0 or int(r["motor"]) == motor)
            ]
            hits = [rows[i] for i in indexes if rows[i]["outcome"] == "contact"]
            summary = {
                "count": len(indexes),
                "contact": len(hits),
                "approach": sum(r["approach"] == "True" for r in hits),
                "passed": sum(r["passed"] == "True" for r in hits),
                "metrics": [],
            }
            for key, limit in LIMITS.items():
                values = np.array([float(r[key]) for r in hits])
                summary["metrics"].append(
                    [
                        round(float(np.median(values)), 4) if hits else None,
                        int(((values >= 0) & (values <= limit)).sum()),
                        limit,
                    ]
                )
            if motor:
                i = indexes[0]
                assert rows[i]["trial"] == "0"
                end = round(float(rows[i]["end_s"]) * 100) // 10
                pos = tracks[79:end, i, :3]
                summary["trace"] = (
                    np.column_stack(
                        (
                            pos[:, 2],
                            np.linalg.norm(pos[:, :2], axis=1),
                            np.degrees(abs(history[79:end, i, 2])),
                        )
                    )
                    .round(3)
                    .tolist()
                )
                summary["outcome"] = rows[i]["outcome"]
            report[mode].append(summary)
    return report


if __name__ == "__main__":
    out = Path("results/emergency-landing")
    summary = summarize(out)
    (out / "summary.json").write_text(json.dumps(summary, separators=(",", ":")) + "\n")
    for name, groups in summary.items():
        print(name, groups[0], [g["outcome"] for g in groups[1:]])
