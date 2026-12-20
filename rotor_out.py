"""Simulation experiment: recover thrust-axis control without holding heading."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fault_hover import AXES, MIN, Monitor
from model import INERTIA, KT, rotate
from navigation import DT, MIX
from resilience import simulate

G = 9.81
ARM = np.linalg.norm(AXES[0])
J = np.array([[0.0, -1.0], [1.0, 0.0]])


def gains(late=False):
    # Rotating coordinates ordered by the two available torque directions.
    # State = J*position, J*velocity, tilt, rates, two applied moments.
    Q = (
        np.diag([3, 3, 2, 2, 65, 65, 2, 2, 0.05, 0.05])
        if late
        else np.diag([0.06, 0.06, 0.5, 0.5, 80, 80, 2, 2, 0.05, 0.05])
    )
    P = Q.copy()
    policy = []
    for i in reversed(range(2600)):
        r = i * DT * (G - 2 * MIN) * abs(MIX[0, 3]) / INERTIA[2]
        rot = np.cos(r * DT) * np.eye(2) - np.sin(r * DT) * J
        a = np.eye(10)
        a[8:, 8:] = np.eye(2) * 0.1 / (0.1 + DT)
        b = np.zeros((10, 2))
        b[8:] = np.eye(2) * DT / (0.1 + DT)
        a[6:8, 6:8] += DT * r * J
        a[6] += DT / INERTIA[0] * a[8]
        b[6] = DT / INERTIA[0] * b[8]
        a[7] += DT / INERTIA[1] * a[9]
        b[7] = DT / INERTIA[1] * b[9]
        a[4:6, 4:6] = rot
        a[4:6] += DT * a[6:8]
        b[4:6] = DT * b[6:8]
        a[2:4, 2:4] = rot * (1 - 0.3 * DT)
        a[2:4, 4:6] = rot * G * DT
        a[:2, :2] = rot
        a[:2] += DT * a[2:4]
        k = np.linalg.solve(np.eye(2) * 0.6 + b.T @ P @ b, b.T @ P @ a)
        P = Q + a.T @ P @ (a - b @ k)
        P = (P + P.T) / 2
        policy.append(-k)
    return np.array(policy[::-1])


# Brake time, minimum thrust, initial lean, lift boost, error cap, delay ticks.
MODES = {
    "previous": (0.1, MIN, 0, 0, 0, 0),
    "recovery": (0.1, MIN, 0.9, 2.0, 2.8, 0),
    "delay50": (0.1, MIN, 0.9, 2.0, 2.8, 5),
    "coast": (0.1, 0.0, 0, 0.8, 2.0, 0),
    "brake": (0.01, 0.0, 0, 0.8, 2.0, 0),
}


class Recovery:
    def __init__(self, modes):
        self.tau, self.floor, self.lean, self.boost, self.cut, self.delay = np.array(
            [MODES[x] for x in modes]
        ).T
        self.baseline = np.array(modes) == "previous"
        self.detector = Monitor(self.baseline, 0, 0)
        self.policy = gains()
        self.late = gains(True)
        self.history = []

    def position_mix(self, tick, idx, spin):
        return np.clip((spin - 1.35) / 0.9, 0.0, 1.0)

    def __call__(self, tick, demand, gyro, rpm, xy, vel, qhat, integral):
        d = self.detector
        demand = d(tick, demand, gyro, rpm)
        self.active = (~self.baseline) & (d.first >= 0) & (tick >= d.first + self.delay)
        idx = np.flatnonzero(self.active)
        if not len(idx):
            return demand
        # The detector identifies the arm. This emergency mode assumes
        # the alarm indicates complete loss.
        lost = d.motor[idx]
        pair = lost ^ 2
        opp = lost ^ 1
        # Opposite arm supplies one-sided torque. Differential thrust
        # from the remaining pair supplies the perpendicular moment.
        basis = np.stack([AXES[pair], AXES[opp]], axis=1) / ARM
        inv = qhat[idx].copy()
        inv[:, 1:] *= -1

        def project(x):
            return np.einsum("nij,nj->ni", basis, x[:, :2])

        def horizontal(x):
            return project(
                rotate(inv, np.column_stack((x[idx] @ J.T, np.zeros(len(idx)))))
            )

        z = np.tile([0.0, 0.0, 1.0], (len(idx), 1))
        tilt = project(np.cross(rotate(inv, z), z))
        current = KT * rpm[idx] ** 2
        moment = project(current @ AXES)
        state = np.column_stack(
            (
                horizontal(xy - integral * 0.13),
                horizontal(vel),
                tilt,
                project(gyro[idx]),
                moment[:, 0],
                current[np.arange(len(idx)), opp] * ARM,
            )
        )
        state[:, 4] -= self.lean[idx] * np.maximum(0, 1 - abs(gyro[idx, 2]) / 0.9)
        # Blend tilt stabilization and position control by measured spin.
        slot = np.clip(np.rint(abs(gyro[idx, 2]) / 0.00475).astype(int), 0, 2400)
        k = self.policy[slot]
        mix = self.position_mix(tick, idx, abs(gyro[idx, 2]))[:, None, None]
        state[:, :2] *= np.minimum(
            1, self.cut[idx] / np.maximum(0.01, np.linalg.norm(state[:, :2], axis=1))
        )[:, None]
        k = k * (1 - mix) + mix * self.late[slot]
        cmd = np.einsum("nij,nj->ni", k, state)
        torque = np.clip(cmd[:, 0], -1.2, 1.2)
        other = np.clip(cmd[:, 1] / ARM, self.floor[idx], 4)
        total = (
            demand[idx].sum(axis=1)
            - other
            + self.boost[idx]
            * np.exp(-(((tick - d.first[idx] - self.delay[idx]) / 38) ** 2))
        )
        demand[idx] = MIN
        demand[idx, opp] = other
        self.other = np.zeros(len(gyro))
        self.other[idx] = other
        demand[idx, pair] = 0.5 * (total + torque / ARM)
        demand[idx, pair ^ 1] = 0.5 * (total - torque / ARM)
        return demand

    def update(self, rpm, requested):
        result = rpm + DT / (0.1 + DT) * (requested - rpm)
        d = self.detector
        idx = np.flatnonzero(self.active & (self.floor == 0))
        col = d.motor[idx] ^ 1
        if len(idx):
            target = np.sqrt(self.other[idx] / KT)
            result[idx, col] = rpm[idx, col] + np.where(
                target < rpm[idx, col], DT / (DT + self.tau[idx]), DT / (0.1 + DT)
            ) * (target - rpm[idx, col])
        return result

    def record(self, tick, w, v, p, q, rotor, live):
        if tick % 10 == 9:
            self.history.append(np.column_stack((w, v, rotor)))


def study(count, seed, step=None, modes=tuple(MODES)):
    cases = {f"{m}_m{i + 1}": (1, 0, True, 0) for m in modes for i in range(4)}
    motor = np.tile(np.repeat(np.arange(4), count), len(modes))
    control = Recovery(np.repeat(modes, 4 * count))
    rows, tracks = simulate(
        count, seed, step, cases=cases, motor=motor, feedback=control
    )
    history = np.asarray(control.history)
    assert np.isfinite(history).all()
    assert np.all(history[80:, np.arange(len(rows)), 6 + motor] == 0)
    for i, row in enumerate(rows):
        alarm = control.detector.first[i]
        row.update(
            mode=row["case"].rsplit("_", 1)[0],
            lost=int(motor[i] + 1),
            detected=int(control.detector.motor[i] + 1) if alarm >= 0 else None,
            alarm_s=round(alarm * DT, 2) if alarm >= 0 else None,
            spin_19_dps=abs(np.degrees(history[189, i, 2]))
            if row["stop_s"] > 19
            else None,
            spin_24_dps=abs(np.degrees(history[-1, i, 2]))
            if row["final_window_m"] is not None
            else None,
        )
    return rows, tracks, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=271828)
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/rotor-out"))
    args = p.parse_args()
    if args.count < 1:
        p.error("count must be positive")
    step = None
    if args.elodin:
        from navigation_elodin import build

        step = build(DT)
    rows, tracks, history = study(args.count, args.seed, step)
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
    for m in MODES:
        batch = [r for r in rows if r["mode"] == m]
        print(
            m,
            len(batch),
            sum(r["passed"] for r in batch),
            sum(r["final_window_m"] is None for r in batch),
        )


if __name__ == "__main__":
    main()
