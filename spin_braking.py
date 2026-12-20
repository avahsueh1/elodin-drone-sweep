"""Simulated landing. The optional yaw torque requires a hypothetical extra actuator."""

import argparse
import csv
from pathlib import Path

import numpy as np

from landing import LIMITS, Landing, study
from navigation import DT

# Maximum external torque (N m) and extra brake delay (100 Hz ticks).
PROFILES = {
    "original": (0.0, 0),
    "rotors": (0.0, 0),
    "assisted": (1.24, 0),
    "delayed": (1.24, 5),
    "weaker": (0.99, 0),
}


class Brake(Landing):
    def __init__(self, modes):
        super().__init__(modes)
        self.cap, self.lag = np.array([PROFILES[x] for x in modes]).T
        self.rotors = modes == "rotors"
        self.yaw_torque = np.zeros(len(modes))
        self.trigger = np.full(len(modes), -1)
        self.peak = np.zeros(len(modes))
        self.impulse = np.zeros(len(modes))

    def descent(self, tick, vertical, height, vz, qhat):
        result = super().descent(tick, vertical, height, vz, qhat)
        ready = (self.start >= 0) & (height <= 0.55) & (self.trigger < 0)
        self.trigger[ready] = tick
        return result

    def __call__(self, tick, demand, gyro, rpm, xy, vel, qhat, integral):
        result = super().__call__(tick, demand, gyro, rpm, xy, vel, qhat, integral)
        rate = gyro[:, 2]
        active = (self.trigger >= 0) & (tick >= self.trigger + self.lag)
        # Separate experiment using only the existing motors. Shift a small
        # amount of collective to the opposing arm late in the descent.
        idx = np.flatnonzero(self.rotors & active & (abs(rate) > np.pi / 2))
        lost = self.detector.motor[idx]
        result[idx, lost ^ 1] += 0.12
        result[idx, lost ^ 2] -= 0.06
        result[idx, lost ^ 3] -= 0.06
        # Extra torque is bounded and filtered. Never overwrite angular rates.
        cmd = -np.sign(rate) * np.clip(
            0.095 + 1.2 * (abs(rate) - np.radians(76)), 0, self.cap
        )
        self.yaw_torque += DT / (DT + 0.04) * (active * cmd - self.yaw_torque)
        return result

    def record(self, tick, w, v, p, q, rotor, live):
        applied = np.abs(self.yaw_torque) * live
        self.peak = np.maximum(self.peak, applied)
        self.impulse += applied * DT
        super().record(tick, w, v, p, q, rotor, live)


def run(count, seed, step=None):
    modes = np.repeat(list(PROFILES), count * 4)
    control = Brake(modes)
    rows, tracks, history = study(
        count, seed, step, strategies=tuple(PROFILES), factory=lambda _: control
    )
    assert np.isfinite(history).all() and np.isfinite(tracks).all()
    assert (control.peak <= control.cap + 1e-10).all()
    for i, r in enumerate(rows):
        assert r["mode"] == modes[i]
        r["seed"] = seed
        r["passed"] = bool(r["passed"] and r["spin_dps"] < LIMITS["spin_dps"])
        r["brake_peak_nm"] = control.peak[i]
        r["brake_impulse_nms"] = control.impulse[i]
    return rows, tracks, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, nargs="+", default=[17303, 40427, 81971])
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/spin-braking"))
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
