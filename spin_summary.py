"""Export portfolio statistics and time series from the spin evaluation."""

import csv
import json
from pathlib import Path

import numpy as np

from landing import LIMITS
from touchdown_spin import PROFILES


def summarize(folder):
    with (folder / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    history = np.load(folder / "tracks.npz")["history"]
    assert history.shape[1] == len(rows)
    report = {}
    base = {}
    for mode in PROFILES:
        block = [(i, r) for i, r in enumerate(rows) if r["mode"] == mode]
        contacts = {
            (r["motor"], r["trial"]): r for _, r in block if r["outcome"] == "contact"
        }
        if mode == "baseline":
            base = contacts
        paired = base.keys() & contacts.keys()
        stats = {}
        for k in [*LIMITS, "end_s", "peak_radius_m"]:
            values = [float(r[k]) for r in contacts.values()]
            stats[k] = round(float(np.median(values)), 4) if values else None
        stats.update(
            total=len(block),
            hit=len(contacts),
            four=sum(r["approach"] == "True" for r in contacts.values()),
            five=sum(r["passed"] == "True" for r in contacts.values()),
            spin=sum(
                float(r["spin_dps"]) <= LIMITS["spin_dps"] for r in contacts.values()
            ),
            paired=len(paired),
            lower=sum(
                float(contacts[j]["spin_dps"]) < float(base[j]["spin_dps"])
                for j in paired
            ),
        )
        print(mode, stats)
        stats["examples"] = []
        for i, r in block:
            if r["trial"] == "0":
                stop = round(float(r["end_s"]) * 100) // 10
                spin = np.degrees(abs(history[79:stop, i, 2]))
                stats["examples"].append([r["outcome"], spin.round(1).tolist()])
        report[mode] = stats
    return report


if __name__ == "__main__":
    path = Path("results/touchdown-spin")
    (path / "summary.json").write_text(
        json.dumps(summarize(path), separators=(",", ":")) + "\n"
    )
