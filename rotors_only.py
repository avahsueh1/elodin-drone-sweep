"""Simulated three-rotor landing using motor forces alone."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fault_hover import AXES, MIN
from landing import LIMITS, Landing, study
from navigation import DT, MIX
from rotor_out import ARM

# Rail displacement (m) and travel time (s). None keeps rotating recovery.
PROFILES = {
    "original": (None, 1.0),
    "rapid": (None, 1.0),
    "fixed": (0.0, 1.0),
    "short": (0.09, 1.0),
    "shift": (0.10, 1.0),
    "slow": (0.10, 2.0),
    "half_arm": (0.12, 1.0),
}


class Rebalance(Landing):
    def __init__(self, modes):
        super().__init__(modes)
        self.stroke, self.travel = np.array([PROFILES[x] for x in modes], dtype=float).T
        self.rapid = modes == "rapid"
        self.wait[self.rapid] = 370
        self.moment_offset = np.zeros((len(modes), 2))

    def descent(self, tick, vertical, height, vz, qhat):
        base = super().descent(tick, vertical, height, vz, qhat)
        # Fixed-frame comparison: faster descent and a late slowdown.
        target = np.clip(0.30 + 0.8 * height, 0.30, 2.65)
        faster = 9.81 + np.clip(4 * (-target - vz), -2, 2)
        return np.where(self.rapid & (self.start >= 0), faster, base)

    def __call__(self, tick, demand, gyro, rpm, xy, vel, qhat, integral):
        original = demand @ MIX
        result = super().__call__(tick, demand, gyro, rpm, xy, vel, qhat, integral)
        idx = np.flatnonzero(self.active & (self.stroke >= 0))
        if len(idx):
            lost = self.detector.motor[idx]
            opp = lost ^ 1
            pair = lost ^ 2
            elapsed = (tick - self.detector.first[idx]) * DT
            fraction = (
                self.stroke[idx] / ARM * np.minimum(1, elapsed / self.travel[idx])
            )
            # Translate the parallel thrust axes toward the detected failed arm.
            # r cross F changes in roll and pitch only. The yaw moment still
            # comes solely from the original reaction torque per rotor.
            self.moment_offset[idx] = AXES[lost] * fraction[:, None]
            lift = original[idx, 0]
            torque = original[idx, 1:3]
            # Project body torque onto the two orthogonal moment arms.
            one = lift * fraction + (torque * AXES[opp]).sum(axis=1) / ARM**2
            one = np.maximum(one, MIN)
            diff = (torque * AXES[pair]).sum(axis=1) / ARM**2
            result[idx, opp] = one
            result[idx, pair] = 0.5 * (lift - one + diff)
            result[idx, pair ^ 1] = 0.5 * (lift - one - diff)
        return result


def run(count, seed, step=None):
    rows, tracks, history = study(
        count, seed, step, strategies=tuple(PROFILES), factory=Rebalance
    )
    assert np.isfinite(history).all() and np.isfinite(tracks).all()
    for i, r in enumerate(rows):
        assert np.all(history[80:, i, 5 + r["motor"]] == 0)
        r["seed"] = seed
        r["passed"] = bool(r["passed"] and r["spin_dps"] < LIMITS["spin_dps"])
    return rows, tracks, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, nargs="+", default=[24617, 53267, 91711])
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/rotors-only"))
    args = p.parse_args()
    if args.count < 1:
        p.error("count must be positive")
    step = None
    if args.elodin:
        from navigation_elodin import build

        step = build(DT)
    rows = []
    if len(set(args.seed)) != len(args.seed):
        p.error("provide distinct seeds")
    for seed in args.seed:
        batch, tracks, history = run(args.count, seed, step)
        rows.extend(batch)
        if seed == args.seed[0]:
            examples = np.arange(0, len(batch), args.count)
            example_rates = history[:, examples, 2].copy()
            example_heights = tracks[:, examples, 2].copy()
        del tracks, history
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.out / "tracks.npz",
        rates=example_rates,
        heights=example_heights,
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
