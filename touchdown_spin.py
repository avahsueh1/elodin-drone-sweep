"""Paired simulation of controller timing and hypothetical yaw resistance."""

import argparse
import csv
from pathlib import Path

import numpy as np

from landing import LIMITS, Landing, study
from navigation import DT

# Speed cap (m/s), minimum wait (ticks), yaw drag coefficient,
# optional position feedback ramp start (seconds, None disables).
PROFILES = {
    "baseline": (1.45, 450, 0.0, None),
    "early": (1.45, 150, 0.0, None),
    "shorter": (2.4, 370, 0.0, None),
    "light": (1.45, 450, 0.005, None),
    "strong": (1.45, 450, 0.04, None),
    "timed": (1.45, 450, 0.04, 3.7),
    "stronger": (1.45, 450, 0.05, None),
}


class SpinLanding(Landing):
    def __init__(self, modes):
        super().__init__(modes)
        self.cap, self.wait, self.yaw_drag, self.blend = np.array(
            [PROFILES[x] for x in modes], dtype=float
        ).T

    def position_mix(self, tick, idx, spin):
        original = super().position_mix(tick, idx, spin)
        elapsed = (tick - self.detector.first[idx]) * DT
        return np.maximum(
            original,
            np.clip((elapsed - np.nan_to_num(self.blend[idx], nan=np.inf)) / 2, 0, 1),
        )

    def descent(self, tick, vertical, height, vz, qhat):
        base = super().descent(tick, vertical, height, vz, qhat)
        target = np.clip(0.3 + 0.8 * height, 0.3, self.cap)
        corrected = 9.81 + np.clip(4 * (-target - vz), -2, 2)
        return np.where(self.start >= 0, corrected, base)


def run(count, seed, step=None):
    return study(count, seed, step, strategies=tuple(PROFILES), factory=SpinLanding)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=90210)
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/touchdown-spin"))
    args = p.parse_args()
    if args.count < 1:
        p.error("count must be positive")
    step = None
    if args.elodin:
        from navigation_elodin import build

        step = build(DT)
    rows, tracks, history = run(args.count, args.seed, step)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.out / "tracks.npz",
        tracks=tracks,
        history=history,
        seed=args.seed,
        backend="Elodin" if step else "NumPy",
    )
    for m in PROFILES:
        batch = [r for r in rows if r["mode"] == m]
        hits = [r for r in batch if r["outcome"] == "contact"]
        print(
            m,
            len(batch),
            len(hits),
            sum(r["approach"] for r in batch),
            sum(r["passed"] for r in batch),
        )
        if hits:
            print(
                {
                    k: round(float(np.median([x[k] for x in hits])), 3)
                    for k in [*LIMITS, "end_s", "peak_radius_m"]
                }
            )


if __name__ == "__main__":
    main()
