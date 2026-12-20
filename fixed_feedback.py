"""Reference tracking for the stock fixed-frame model after rotor loss."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from landing import LIMITS, Landing, study
from model import CURVE, INERTIA, KT, advance_quaternion, rotate
from navigation import DT, MIX

LOW, HIGH = np.sqrt(KT) * CURVE[[0, -1], 3]


def step(x, u, t, m):
    p, v, q, w, s = np.split(x, [3, 6, 10, 13], axis=1)
    s = (10 * s + u) / 11
    a = s**2 @ MIX[[m ^ 1, m ^ 2, m ^ 3]]
    air = v.copy()
    air[:, 0] -= 1.8 + 0.5 * np.sin(t)
    air[:, 1] += 0.8 + 1.2 * ((t >= 9) & (t < 12))
    f = (
        rotate(q, np.column_stack((np.zeros((len(x), 2)), a[:, 0])))
        - [0, 0, 9.81]
        - 0.1 * air * np.linalg.norm(air, axis=1, keepdims=True)
    )
    w = w + DT * (a[:, 1:] - np.cross(w, w * INERTIA)) / INERTIA
    q = advance_quaternion(q, w, DT)
    v = v + DT * f
    return np.column_stack((p + DT * v, v, q, w, s))


def design(data, m):
    """Linearize the nominal path and solve the finite horizon Riccati recursion."""
    clamp = data["clamp"]
    x0 = data["start"]
    u = np.repeat(data["controls"], 5, axis=0)
    ref = np.empty((len(u) + 1, 16))
    ref[0] = x0
    for i in range(len(u)):
        ref[i + 1] = step(
            ref[i : i + 1], u[i : i + 1], np.array([8.02 + i * DT + 1e-6]), m
        )[0]
    delta = 1e-5
    x = np.column_stack([ref[:-1], u])
    pair = (x[:, None, :] + delta * np.vstack((np.eye(19), -np.eye(19)))).reshape(
        -1, 19
    )
    out = step(
        pair[:, :16], pair[:, 16:], np.repeat(8.020001 + np.arange(len(u)) * DT, 38), m
    ).reshape(len(u), 38, 16)
    jac = ((out[:, :19] - out[:, 19:]) / (2 * delta)).transpose(0, 2, 1)
    q = np.diag([0.1, 0.1, 2, 0.1, 0.1, 1, 30, 90, 90, 30, 1, 1, 0.4, 0.05, 0.05, 0.05])
    p = np.diag([100, 100, 4e6, 500, 500, 1e4, 30, 5000, 5000, 30, 2, 2, 500, 0, 0, 0])
    gain = np.empty((len(u), 3, 16))
    for i in reversed(range(len(u))):
        a, b = jac[i, :, :16], jac[i, :, 16:]
        margin = np.minimum(HIGH - u[i], u[i] - LOW)
        r = np.diag(0.5 + clamp * 0.03 / (0.015 + margin) ** 2)
        gain[i] = -np.linalg.solve(b.T @ p @ b + r, b.T @ p @ a)
        p = q + a.T @ p @ (a + b @ gain[i])
        p = (p + p.T) / 2
    return ref[:-1], u, gain


class Track(Landing):
    def __init__(self, modes, plans):
        super().__init__(modes)
        self.plans = plans
        self.modes = modes
        self.peak = np.zeros(len(modes))
        self.transverse = np.full(len(modes), np.nan)

    def record(self, tick, w, v, p, q, rotor, live):
        # This logging path never feeds the controller.
        super().record(tick, w, v, p, q, rotor, live)
        tilt = np.degrees(
            np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1))
        )
        self.peak[live] = np.maximum(self.peak[live], tilt[live])
        hit = live & (p[:, 2] <= 0)
        self.transverse[hit] = np.degrees(np.linalg.norm(w[hit, :2], axis=1))

    def descent(self, tick, vertical, height, vz, qhat):
        self.height = height
        self.vz = vz
        return super().descent(tick, vertical, height, vz, qhat)

    def __call__(self, tick, demand, gyro, rpm, xy, vel, qhat, integral):
        result = super().__call__(tick, demand, gyro, rpm, xy, vel, qhat, integral)
        if not self.active.any():
            return result
        d = self.detector
        # After detection, propagate from the alarm attitude with the
        # current gyro. Avoid delayed GPS corrections during fast tilts.
        if not hasattr(self, "q"):
            self.q = qhat.copy()
        self.q = np.where(
            (d.first < tick)[:, None] & self.active[:, None],
            advance_quaternion(self.q, gyro, DT),
            qhat,
        )
        for mode, plans in self.plans.items():
            if plans is None:
                continue
            for m, (ref, u, gain) in enumerate(plans):
                idx = np.flatnonzero(
                    self.active & (d.motor == m) & (self.modes == mode)
                )
                if not len(idx):
                    continue
                self.start[idx] = d.first[idx]
                j = np.minimum(tick - d.first[idx], len(u) - 1)
                motors = [m ^ 1, m ^ 2, m ^ 3]
                x = np.column_stack(
                    (
                        xy[idx],
                        self.height[idx],
                        vel[idx],
                        self.vz[idx],
                        self.q[idx],
                        gyro[idx],
                        rpm[idx][:, motors] * np.sqrt(KT),
                    )
                )
                error = x - ref[j]
                speed = u[j] + np.einsum("nij,nj->ni", gain[j], error)
                result[np.ix_(idx, motors)] = np.clip(speed, LOW, HIGH) ** 2
        return result


PROFILES = ("flare", "replay", "feedback")


@lru_cache(maxsize=1)
def policies():
    data = json.loads(
        Path(__file__).with_name("fixed_plans.json").read_text(encoding="utf-8-sig")
    )
    paths = [design(data[str(m + 1)], m) for m in range(4)]
    return {
        "flare": None,
        "replay": [(ref, u, np.zeros_like(k)) for ref, u, k in paths],
        "feedback": paths,
    }


def run(count, seed, step=None):
    def factory(modes):
        nonlocal controller
        controller = Track(modes, policies())
        return controller

    controller = None
    rows, tracks, history = study(
        count, seed, step, strategies=PROFILES, factory=factory
    )
    assert np.isfinite(history).all() and np.isfinite(tracks).all()
    for i, r in enumerate(rows):
        assert np.all(history[80:, i, 5 + r["motor"]] == 0)
        r["seed"] = seed
        r["passed"] = bool(r["passed"] and r["spin_dps"] < LIMITS["spin_dps"])
        r["peak_tilt_deg"] = controller.peak[i]
        r["transverse_dps"] = (
            controller.transverse[i] if r["outcome"] == "contact" else None
        )
    return rows, tracks, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, nargs="+", default=[18433, 56113, 97003])
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/fixed-frame-control"))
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
