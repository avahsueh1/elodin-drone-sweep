"""Offline single-rotor fault detection and allocation study."""

import argparse
import csv
from pathlib import Path

import numpy as np

from model import CURVE, INERTIA, KT
from navigation import DT, MIX
from resilience import simulate

# Remaining output, rotor index, compensate, extra latency in ticks, efficiency bias.
RUNS = {
    "healthy": (1, 0, False, 0, 0),
    "monitor": (1, 0, True, 0, 0),
    "weak_fixed": (0.8, 0, False, 0, 0),
    "weak_auto": (0.8, 0, True, 0, 0),
    "half_fixed": (0.5, 0, False, 0, 0),
    "half_auto": (0.5, 0, True, 0, 0),
    "delay250": (0.5, 0, True, 25, 0),
    "delay750": (0.5, 0, True, 75, 0),
    "low_estimate": (0.5, 0, True, 0, -0.1),
    "high_estimate": (0.5, 0, True, 0, 0.1),
    "quarter_fixed": (0.25, 0, False, 0, 0),
    "quarter_auto": (0.25, 0, True, 0, 0),
    "loss_fixed": (0, 0, False, 0, 0),
    "loss_auto": (0, 0, True, 0, 0),
}
for motor_id in range(1, 4):
    for enabled in [False, True]:
        RUNS[f"half_m{motor_id + 1}_{'auto' if enabled else 'fixed'}"] = (
            0.5,
            motor_id,
            enabled,
            0,
            0,
        )
MAX = KT * CURVE[-1, 3] ** 2
MIN = KT * CURVE[0, 3] ** 2
AXES = MIX[:, 1:3]
YAW = np.sign(MIX[:, 3])


def allocate(demand, efficiency):
    """Shift thrust along the yaw direction if that preserves lift, roll and pitch."""
    lo, hi = MIN * efficiency - demand, MAX * efficiency - demand
    lower = np.where(YAW > 0, lo, -hi).max(axis=1)
    upper = np.where(YAW > 0, hi, -lo).min(axis=1)
    shift = np.where(lower <= upper, np.clip(0, lower, upper), 0.0)
    return np.clip((demand + shift[:, None] * YAW) / efficiency, MIN, MAX)


class Monitor:
    def __init__(self, enabled, delay, bias):
        self.enabled = enabled
        self.delay = delay
        self.bias = bias
        self.previous = None
        self.moment = np.zeros((len(enabled), 2))
        self.thrust = np.zeros((len(enabled), 4))
        self.index = np.arange(len(enabled))
        self.first = np.full(len(enabled), -1)
        self.motor = np.zeros(len(enabled), int)
        self.est = np.ones(len(enabled))
        self.samples = []

    def __call__(self, tick, demand, gyro, rpm):
        # Current RPM generated the torque seen in the preceding gyro increment.
        if self.previous is not None:
            thrust = KT * rpm**2
            measured = (gyro - self.previous) * INERTIA / DT + np.cross(
                self.previous, self.previous * INERTIA
            )
            residual = thrust @ AXES - measured[:, :2]
            self.moment += 0.1 * (residual - self.moment)
            self.thrust += 0.1 * (thrust - self.thrust)
            deficits = self.moment @ AXES.T / (AXES[0] @ AXES[0])
            candidate = deficits.argmax(axis=1)
            detected = (self.first < 0) & (deficits.max(axis=1) > 0.38)
            self.first[detected] = tick
            self.motor[detected] = candidate[detected]
            idx = (self.index, self.motor)
            self.est = np.clip(
                1 - deficits[idx] / np.maximum(self.thrust[idx], 0.1) + self.bias,
                0.05,
                1,
            )
        self.previous = gyro.copy()
        active = self.enabled & (self.first >= 0) & (tick >= self.first + self.delay)
        result = demand.copy()
        if active.any():
            efficiency = np.ones_like(demand[active])
            efficiency[np.arange(len(efficiency)), self.motor[active]] = self.est[
                active
            ]
            result[active] = allocate(demand[active], efficiency)
        if tick % 10 == 9:
            self.samples.append(np.column_stack((np.where(active, self.est, 1.0), rpm)))
        return result


def study(count, seed, step=None):
    cases = {k: (1, 0, True, v[0]) for k, v in RUNS.items()}
    _, motor, enabled, delay, bias = np.repeat(list(RUNS.values()), count, axis=0).T
    observer = Monitor(enabled.astype(bool), delay, bias)
    rows, tracks = simulate(
        count, seed, step, cases=cases, motor=motor.astype(int), controller=observer
    )
    telemetry = np.asarray(observer.samples)
    for i, row in enumerate(rows):
        tick = int(observer.first[i])
        row.update(
            first_alarm_s=tick * DT if 0 <= tick < row["stop_s"] / DT else None,
            detected_motor=int(observer.motor[i]) + 1
            if 0 <= tick < row["stop_s"] / DT
            else None,
            actual_motor=int(motor[i]) + 1 if RUNS[row["case"]][0] < 1 else None,
            peak_rpm=float(telemetry[: int(row["stop_s"] * 10), i, 1:].max()),
        )
    return rows, tracks, telemetry


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=181226)
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/fault-hover"))
    args = p.parse_args()
    step = None
    if args.elodin:
        from navigation_elodin import build

        step = build(DT)
    rows, tracks, telemetry = study(args.count, args.seed, step)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "flights.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.out / "replay.npz",
        tracks=tracks,
        telemetry=telemetry,
        seed=args.seed,
        backend="Elodin" if step else "NumPy",
    )
    for name in RUNS:
        r = [x for x in rows if x["case"] == name]
        print(
            name,
            sum(x["passed"] for x in r),
            sum(x["detected_motor"] != x["actual_motor"] for x in r),
            round(np.median([x["peak_radius_after_8s_m"] for x in r]), 3),
        )


if __name__ == "__main__":
    main()
