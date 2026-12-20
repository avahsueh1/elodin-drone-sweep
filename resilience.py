"""Paired, offline 100 Hz hover experiments. Run from the repository root."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model import CURVE, INERTIA, KT, advance_quaternion, rotate
from navigation import ALLOCATE, DT, MIX

# Wind multiplier, GPS outage seconds, inertial bridging, rotor 1 effectiveness.
CASES = {
    "calm": (0, 0, True, 1),
    "wind": (1, 0, True, 1),
    "gust": (2, 0, True, 1),
    "coast4": (1, 4, False, 1),
    "bridge4": (1, 4, True, 1),
    "coast8": (1, 8, False, 1),
    "bridge8": (1, 8, True, 1),
    "weak": (1, 0, True, 0.8),
    "half": (1, 0, True, 0.5),
    "loss": (1, 0, True, 0),
}
FAULT = 8
SECONDS = 24


def fuse(position, velocity, fix, speed, valid):
    """Correct a horizontal inertial estimate with a 5 Hz GPS sample."""
    position += np.where(valid[:, None], 0.35 * (fix - position), 0)
    velocity += np.where(valid[:, None], 0.55 * (speed - velocity), 0)


def simulate(
    count,
    seed,
    step=None,
    *,
    cases=CASES,
    motor=0,
    controller=None,
    feedback=None,
    descent=None,
    yaw_drag=None,
    yaw_torque=None,
    moment_offset=None,
):
    rng = np.random.default_rng(seed)
    wind, duration, bridge, strength = np.repeat(list(cases.values()), count, axis=0).T
    n = len(wind)

    def noise(sd, dims):
        return np.tile(rng.normal(0, sd, (count, dims)), (len(cases), 1))

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    p = np.column_stack((noise(0.45, 2), np.full(n, 10.0)))
    v = noise(0.15, 3)
    q = unit(np.column_stack((np.ones(n), noise(0.025, 3))))
    omega = noise(0.05, 3)
    rpm = np.full((n, 4), np.sqrt(9.81 / (4 * KT)))
    z = np.tile([0.0, 0.0, 1.0], (n, 1))
    # A level reference and initial heading are available at initialization.
    qhat = unit(q + np.column_stack((np.zeros(n), noise(0.003, 3))))
    gyro_bias, acc_bias = noise(0.0006, 3), noise(0.025, 3)
    gps_bias = noise(0.08, 2)
    integral = np.zeros((n, 2))
    accel = np.zeros((n, 3))
    last_speed = v.copy()
    live = np.ones(n, bool)
    stop = np.full(n, SECONDS, float)
    peak_z, peak_xy, tail, peak_tilt, sum_sq = np.zeros((5, n))
    trace = []
    for tick in range(SECONDS * 100):
        t = tick * DT
        outage = (t >= FAULT) & (t < FAULT + duration)
        gyro = omega + gyro_bias + noise(0.005, 3)
        inv = q.copy()
        inv[:, 1:] *= -1
        # Specific force in the body frame includes thrust and aerodynamic drag.
        imu = rotate(inv, accel + 9.81 * z) + acc_bias + noise(0.06, 3)
        if tick % 20 == 0:
            fix = p[:, :2] + gps_bias + noise(0.18, 2)
            speed = v[:, :2] + noise(0.08, 2)
            if tick == 0:
                xy, vel = fix.copy(), speed.copy()
            else:
                fuse(xy, vel, fix, speed, ~outage)
            # Complementary attitude correction: recover world specific-force
            # direction from GPS velocity changes and an ideal vertical channel.
            measured = np.column_stack((speed, v[:, 2]))
            if tick:
                reference = unit((measured - last_speed) / 0.2 + 9.81 * z)
                ih = qhat.copy()
                ih[:, 1:] *= -1
                correction = np.cross(unit(imu), rotate(ih, reference))
                ready = ~outage & ((duration == 0) | (t != FAULT + duration))
                qhat = advance_quaternion(qhat, correction * ready[:, None], 0.04)
            last_speed = np.where(outage[:, None], last_speed, measured)
        integral = np.clip(integral - DT * xy, -2, 2)
        command = np.clip(-1.15 * xy - 1.85 * vel + 0.24 * integral, -2, 2)
        vertical = 9.81 + 5 * (10 - p[:, 2]) - 3.6 * v[:, 2]
        if descent is not None:
            vertical = descent(tick, vertical, p[:, 2], v[:, 2], qhat)
        desired = unit(np.column_stack((command, vertical)))
        inverse = qhat.copy()
        inverse[:, 1:] *= -1
        torque = INERTIA * (45 * np.cross(z, rotate(inverse, desired)) - 9 * gyro)
        torque[:, 2] = -0.12 * gyro[:, 2]
        collective = vertical / np.maximum(rotate(qhat, z)[:, 2], 0.6)
        demand = np.column_stack((collective, torque)) @ ALLOCATE
        if controller is not None:
            demand = controller(tick, demand, gyro, rpm)
        if feedback is not None:
            demand = feedback(tick, demand, gyro, rpm, xy, vel, qhat, integral)
        requested = np.clip(
            np.sqrt(np.maximum(0, demand) / KT), CURVE[0, 3], CURVE[-1, 3]
        )
        if feedback is not None:
            rpm = feedback.update(rpm, requested)
        else:
            rpm += DT / (0.1 + DT) * (requested - rpm)
        rotor = rpm**2 * KT
        if t >= FAULT:
            rotor[np.arange(n), motor] *= strength
        wrench = rotor @ MIX
        if moment_offset is not None:
            # Common translation of parallel thrust axes. No yaw component.
            wrench[:, 1:3] += moment_offset * wrench[:, :1]
        if yaw_drag is not None:
            # Optional quadratic body yaw resistance (N m per (rad/s)^2).
            wrench[:, 3] -= yaw_drag * omega[:, 2] * np.abs(omega[:, 2])
        if yaw_torque is not None:
            wrench[:, 3] += yaw_torque
        air = v.copy()
        if t >= 3:
            air[:, 0] -= wind * (1.8 + 0.5 * np.sin(t))
            air[:, 1] += wind * (0.8 + (1.2 if 9 <= t < 12 else 0))
        force = (
            rotate(q, z) * wrench[:, :1]
            - 9.81 * z
            - 0.1 * air * np.linalg.norm(air, axis=1, keepdims=True)
        )
        xy += DT * vel
        vel += (
            DT * rotate(qhat, imu)[:, :2] * ((~outage) | bridge.astype(bool))[:, None]
        )
        qhat = advance_quaternion(qhat, gyro, DT)
        if step is None:
            new_w = (
                omega
                + DT * (wrench[:, 1:] - np.cross(omega, omega * INERTIA)) / INERTIA
            )
            new_q = advance_quaternion(q, new_w, DT)
            new_v = v + DT * force
            new_p = p + DT * new_v
        else:
            new_p, new_v, new_q, new_w = step(p, v, q, omega, wrench[:, 1:], force)
        p, v, q, omega = [
            np.where(live[:, None], a, b)
            for a, b in zip((new_p, new_v, new_q, new_w), (p, v, q, omega))
        ]
        if feedback is not None:
            feedback.record(tick, omega, v, p, q, rotor, live)
        accel = force
        tilt = np.rad2deg(np.arccos(np.clip(rotate(q, z)[:, 2], -1, 1)))
        radius = np.linalg.norm(p[:, :2], axis=1)
        failed = live & ((tilt > 75) | (p[:, 2] <= 0))
        stop[failed] = (tick + 1) * DT
        live[failed] = False
        peak_z = np.maximum(peak_z, abs(p[:, 2] - 10))
        peak_tilt = np.maximum(peak_tilt, tilt)
        if tick >= FAULT * 100:
            peak_xy = np.maximum(peak_xy, radius)
        if tick >= (SECONDS - 5) * 100:
            tail = np.maximum(tail, radius)
        sum_sq += np.linalg.norm(xy - p[:, :2], axis=1) ** 2 * live
        if tick % 10 == 9:
            trace.append(np.column_stack((p, q, xy)))
    trace = np.asarray(trace)
    if not np.isfinite(trace).all():
        raise ValueError("Nonfinite state")
    passed = live & (peak_z <= 0.5) & (tail <= 0.75)
    rows = [
        {
            "case": name,
            "trial": i % count,
            "passed": bool(passed[i]),
            "stop_s": stop[i],
            "peak_z_error_m": peak_z[i],
            "peak_tilt_deg": peak_tilt[i],
            "peak_radius_after_8s_m": peak_xy[i],
            "final_window_m": tail[i] if live[i] else None,
            "horizontal_estimate_rmse_m": np.sqrt(sum_sq[i] / (100 * SECONDS))
            if live[i]
            else None,
        }
        for i, name in enumerate(np.repeat(list(cases), count))
    ]
    return rows, trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=181226)
    parser.add_argument("--out", type=Path, default=Path("results/resilience"))
    parser.add_argument("--elodin", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    step = None
    if args.elodin:
        from navigation_elodin import build

        step = build(DT)
    rows, trace = simulate(args.count, args.seed, step)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "seed": args.seed,
        "count": args.count,
        "cases": CASES,
        "backend": "Elodin" if step else "NumPy",
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(args.out / "tracks.npz", tracks=trace)
    for case in CASES:
        g = [r for r in rows if r["case"] == case]
        print(
            case,
            sum(r["passed"] for r in g),
            np.median([r["peak_radius_after_8s_m"] for r in g]),
        )


if __name__ == "__main__":
    main()
