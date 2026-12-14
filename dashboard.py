"""Build a self-contained flight viewer from the Linux workflow artifact."""
from pathlib import Path
import csv
import json
import numpy as np

root = Path(__file__).resolve().parent
out = root / "results/navigation-elodin"
with np.load(out / "positions.npz", allow_pickle=False) as data:
    cases = data["cases"].tolist()
    n = int(data["count"])
    xyz = data["xyz"].transpose(1, 0, 2)
    seed = int(data["seed"])
    assert str(data["backend"]) == "Elodin"
with (out / "trials.csv").open() as f:
    rows = list(csv.DictReader(f))
assert cases == ["free", "hold", "wind_free", "wind", "gps", "route"]
assert xyz.shape == (len(cases) * n, 400, 3) and np.isfinite(xyz).all()
assert len(rows) == len(xyz)
scores = []
for i, row in enumerate(rows):
    assert (row["case"], int(row["trial"])) == (cases[i // n], i % n)
    radius = np.linalg.norm(xyz[i, -50:, :2], axis=1).max()
    height = float(row["peak_height_error_m"])
    visits = int(row["waypoints"])
    passed = radius <= .75 and height <= .5 and (row["case"] != "route" or visits == 4)
    assert np.isclose(radius, float(row["final_5s_max_radius_m"]))
    assert passed == (row["passed"] == "True")
    scores.append([int(passed), float(radius), round(height, 3), visits])
payload = dict(n=n, scores=scores, seed=seed, tracks=xyz.round(4).tolist())
template = (root / "viewer.html").read_text(encoding="utf8")
(out / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":"))), encoding="utf8")
print(f"Verified {len(scores)} scores and wrote {out / 'index.html'}")

