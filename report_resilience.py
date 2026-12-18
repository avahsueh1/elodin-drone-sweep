"""Build a portable report with measured tracks and two previous editor clips."""

import base64
import csv
import json
import shutil
from pathlib import Path

import numpy as np

out = Path("results/resilience")
meta = json.loads((out / "metadata.json").read_text())
check = json.loads((out / "verification.json").read_text())
n = meta["count"]
assert meta["backend"] == "Elodin" and check["frames"] == 240
data = np.load(out / "tracks.npz")["tracks"]
with (out / "trials.csv").open() as f:
    rows = list(csv.DictReader(f))
assert data.shape == (240, len(rows), 9)
tracks = data[:, :, [0, 1, 2, 7, 8]].transpose(1, 0, 2)
assert abs(tracks).max() < 327.67
metrics = []
groups = []
for j, case in enumerate(meta["cases"]):
    batch = rows[j * n : (j + 1) * n]
    for i, r in enumerate(batch):
        assert r["case"] == case and int(r["trial"]) == i
        metrics.append(
            [
                int(r["passed"] == "True"),
                float(r["stop_s"]),
                round(float(r["peak_radius_after_8s_m"]), 2),
                round(float(r["peak_tilt_deg"]), 1),
            ]
        )
    groups.append(
        [
            sum(m[0] for m in metrics[-n:]),
            round(
                float(np.median([float(r["peak_radius_after_8s_m"]) for r in batch])), 2
            ),
            sum(not r["final_window_m"] for r in batch),
        ]
    )
    print(case, groups[-1])
summary = {"meta": meta, "groups": groups, "metrics": metrics, "trial": check["trial"]}
html = Path("resilience.html").read_text(encoding="utf-8")
html = html.replace("__DATA__", json.dumps(summary, separators=(",", ":"))).replace(
    "__TRACKS__",
    base64.b64encode(np.rint(tracks * 100).astype("<i2").tobytes()).decode(),
)
(out / "index.html").write_text(html, encoding="utf-8")
for path in [
    "editor-maneuver/drone-turn-return-discord.mp4",
    "editor-rotors/drone-rotors-discord.mp4",
]:
    shutil.copyfile(Path("results") / path, out / Path(path).name)
