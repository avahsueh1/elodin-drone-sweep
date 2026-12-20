"""Build an offline comparison using full precision CSV scores and 10 Hz tracks."""

import csv
import json
from pathlib import Path

import numpy as np


def build(folder):
    with (folder / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    archive = np.load(folder / "tracks.npz")
    track = archive["tracks"]
    history = archive["history"]
    assert track.shape[1] == len(rows)
    cases = {}
    for motor in range(1, 5):
        indexes = [i for i, r in enumerate(rows) if int(r["lost"]) == motor]
        examples = []
        for outcome in ["True", "False"]:
            pool = [
                i
                for i in indexes
                if rows[i]["mode"] == "recovery" and rows[i]["passed"] == outcome
            ]
            if not pool:
                continue
            pool.sort(key=lambda i: float(rows[i]["peak_radius_after_8s_m"]))
            trial = rows[pool[len(pool) // 2]]["trial"]
            pair = {}
            for i in indexes:
                r = rows[i]
                if r["trial"] != trial or r["mode"] not in (
                    "previous",
                    "recovery",
                    "delay50",
                ):
                    continue
                pose = track[:, i]
                w, x, y, z = pose[:, 3:7].T
                heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                data = np.column_stack(
                    (pose[:, :3], heading, np.degrees(history[:, i, 2]))
                )
                pair[r["mode"]] = [
                    r,
                    data[: int(np.ceil(float(r["stop_s"]) * 10 - 1e-6))]
                    .round(4)
                    .tolist(),
                ]
            examples.append(pair)
        cases[motor] = examples
    totals = {}
    for mode in ("previous", "recovery", "delay50"):
        batch = [r for r in rows if r["mode"] == mode]
        totals[mode] = [sum(r["passed"] == "True" for r in batch), len(batch)]
    html = Path("rotor_report.html").read_text(encoding="utf-8")
    (folder / "index.html").write_text(
        html.replace("__DATA__", json.dumps([cases, totals, str(archive["backend"])])),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build(Path("results/rotor-out"))
