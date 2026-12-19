"""Export measured hover outcomes and a fixed example flight for the portfolio."""

import csv
import json
from pathlib import Path

import numpy as np

from fault_hover import RUNS


def summarize(out):
    with (out / "flights.csv").open() as f:
        rows = list(csv.DictReader(f))
    tracks = np.load(out / "replay.npz")["tracks"]
    n = len(rows) // len(RUNS)
    assert tracks.shape == (240, n * len(RUNS), 9)
    summary = {}
    for j, name in enumerate(RUNS):
        batch = rows[j * n : (j + 1) * n]
        assert all(
            row["case"] == name and int(row["trial"]) == i
            for i, row in enumerate(batch)
        )
        stop = float(batch[0]["stop_s"])
        radius = np.linalg.norm(
            tracks[: int(round(stop * 100)) // 10, j * n, :2], axis=1
        )
        summary[name] = {
            "passed": sum(row["passed"] == "True" for row in batch),
            "stopped": sum(row["final_window_m"] == "" for row in batch),
            "count": n,
            "peak": round(
                float(
                    np.median([float(row["peak_radius_after_8s_m"]) for row in batch])
                ),
                3,
            ),
            "trial0": np.round(radius, 3).tolist(),
        }
    return summary


if __name__ == "__main__":
    out = Path("results/fault-hover")
    (out / "summary.json").write_text(
        json.dumps(summarize(out), separators=(",", ":")) + "\n"
    )
