"""Motor 1 descent experiment, offline only."""

import argparse
import csv
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from fixed_feedback import Track, policies
from landing import LIMITS, score
from model import INERTIA, KT
from navigation import DT, MIX
from resilience import simulate

WINDOW = 215


@lru_cache(maxsize=2)
def predictor(window):
    """Sensitivity of the vertical speed history to initial motion and attitude."""
    import casadi as c

    x = c.SX.sym("x", 8)
    z = c.SX.sym("z")
    loads = c.SX.sym("loads", 6, window)
    v = c.vertcat(x[:2], z)
    q = c.vertcat(c.sqrt(1 - c.sumsqr(x[2:5])), x[2:5])
    w = x[5:8]
    velocities = []
    for i in range(window):
        a = loads[:, i]
        axis = c.vertcat(
            2 * (q[1] * q[3] + q[0] * q[2]),
            2 * (q[2] * q[3] - q[0] * q[1]),
            1 - 2 * c.sumsqr(q[1:3]),
        )
        air = v - c.vertcat(a[4:], 0)
        v = v + DT * (a[0] * axis - c.vertcat(0, 0, 9.81) - 0.1 * air * c.norm_2(air))
        w = w + DT * c.times(
            a[1:4] - c.cross(w, c.times(w, c.DM(INERTIA))), c.DM(1 / INERTIA)
        )
        q = q + 0.5 * DT * c.vertcat(-c.dot(q[1:], w), q[0] * w + c.cross(q[1:], w))
        q = q / c.norm_2(q)
        velocities.append(v)
    path = c.horzcat(*velocities)
    history = path[2, :].T
    return c.Function(
        "observe",
        [x, z, loads],
        [history, c.jacobian(history, x), path[:2, :], c.vertcat(v, q, w)],
    )


def estimate(tick, history):
    """Fit the current state to buffered telemetry at the motor 1 alarm."""
    samples = np.asarray(history)
    window = len(samples) - 1
    xy = samples[:, :2]
    vz = samples[:, 5]
    gyro = samples[:, 10:13]
    rpm = samples[:, 13:]
    thrust = KT * rpm[1:] ** 2
    # Infer the lost thrust from the last few rate increments.
    observed = np.diff(gyro, axis=0) * INERTIA / DT + np.cross(
        gyro[:-1], gyro[:-1] * INERTIA
    )
    axis = MIX[0, 1:3]
    gap = (thrust @ MIX[:, 1:3] - observed[:, :2]) @ axis / (axis @ axis)
    absent = gap[-6:] > 0.5 * thrust[-6:, 0]
    thrust[-6:, 0] *= ~absent
    t = (tick - window + np.arange(window)) * DT
    loads = np.column_stack(
        (thrust @ MIX, 1.8 + 0.5 * np.sin(t), -0.8 - 1.2 * ((t >= 9) & (t < 12)))
    )
    x = samples[0, [3, 4, 7, 8, 9, 10, 11, 12]].copy()
    fn = predictor(window)
    x0 = x.copy()
    scale = np.array([0.07, 0.07, 0.005, 0.005, 0.008, 0.005, 0.005, 0.005])
    for weight in [
        1e-3,
        1e-4,
        1e-5,
        1e-6,
        1e-7,
        1e-8,
        1e-9,
        1e-10,
        1e-11,
        1e-12,
        1e-13,
        1e-14,
        *([1e-14] * 18),
    ]:
        pred, j, _, _ = fn(x, vz[0], loads.T)
        err = vz[1:] - np.asarray(pred).ravel()
        reg = np.diag(weight / scale)
        change = np.linalg.lstsq(
            np.vstack((np.asarray(j), reg)), np.r_[err, reg @ (x0 - x)], rcond=1e-12
        )[0]
        x += np.clip(change, -0.1, 0.1)
        if np.linalg.norm(change) < 1e-10 and weight < 1e-10:
            break

    pred, _, v, end = fn(x, vz[0], loads.T)
    displacement = np.vstack((np.zeros(2), DT * np.cumsum(np.asarray(v).T, axis=0)))
    position = (xy - displacement).mean(axis=0) + displacement[-1]
    return np.r_[
        position, samples[-1, 2], np.asarray(end).ravel(), rpm[-1, 1:] * np.sqrt(KT)
    ], np.max(abs(vz[1:] - np.asarray(pred).ravel()))


@lru_cache(maxsize=2)
def planner(n):
    """Parameterize a multiple-shooting problem by measured state and alarm time."""
    import casadi as c

    from plan_fixed import build

    o = c.Opti()
    X = o.variable(16, n + 1)
    U = o.variable(3, n)
    start = o.parameter(16)
    alarm = o.parameter()
    f = build([1, 2, 3])
    o.subject_to(X[:, 0] == start)
    o.subject_to(
        X[:, 1:] == f.map(n)(X[:, :-1], U, alarm + np.arange(n)[None, :] * 0.05 + 1e-6)
    )
    o.subject_to(o.bounded(0.3401, U, 2.907))
    o.subject_to(c.sum1(X[7:9, :] ** 2) < 0.367)
    o.subject_to(X[2, :-1] > 0)
    o.subject_to(X[2, -1] == -0.0015)
    radius = c.sumsqr(X[:2, -1])
    o.subject_to(radius <= 0.89**2)
    o.subject_to(c.sumsqr(X[3:5, -1]) <= 0.48**2)
    o.subject_to(c.sumsqr(X[7:9, -1]) <= 0.0855**2)
    o.subject_to(X[5, -1] == -0.465)
    # Favor a smaller miss distance when spin has margin.
    excess = o.variable()
    spin = X[12, -1] ** 2
    o.subject_to(excess >= spin - np.deg2rad(89.6) ** 2)
    o.subject_to(excess >= 0)
    o.minimize(
        excess
        + 0.01 * spin
        + 0.009 * radius
        + 0.000004 * c.sumsqr(U[:, 1:] - U[:, :-1])
    )
    template = json.loads(Path(__file__).with_name("motor1_guess.json").read_text())
    for name, var, length in [("X", X, n + 1), ("U", U, n)]:
        guess = np.asarray(template[name])
        o.set_initial(
            var,
            np.array(
                [
                    np.interp(
                        np.linspace(0, 1, length), np.linspace(0, 1, len(row)), row
                    )
                    for row in guess
                ]
            ),
        )
    o.solver(
        "ipopt",
        {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.max_iter": 110,
            "ipopt.tol": 2e-6,
            "ipopt.sb": "yes",
        },
    )
    return o, start, alarm, U, spin


def replan(inputs):
    tick, x = inputs
    best = None
    for n in (71, 75):
        o, start, alarm, u, sq = planner(n)
        o.set_value(start, x)
        o.set_value(alarm, tick * DT)
        try:
            solution = o.solve()
        except RuntimeError:
            continue
        spin = np.degrees(np.sqrt(solution.value(sq)))
        if best is None or spin < best[0]:
            best = spin, solution.value(u).T
        if spin < 89.95:
            break
    return best


class Adaptive(Track):
    def __init__(self, modes, pool=None):
        fixed = policies()["feedback"]
        super().__init__(modes, {"baseline": fixed, "adaptive": fixed})
        self.pool = pool
        self.buffer = deque(maxlen=WINDOW + 1)
        self.schedule = np.full((len(modes), 75, 3), np.nan)
        self.length = np.zeros(len(modes), int)
        self.predicted = np.full(len(modes), np.nan)
        self.residual = np.full(len(modes), np.nan)

    def __call__(self, tick, demand, gyro, rpm, xy, vel, qhat, integral):
        command = super().__call__(tick, demand, gyro, rpm, xy, vel, qhat, integral)
        d = self.detector
        self.buffer.append(
            np.column_stack((xy, self.height, vel, self.vz, qhat, gyro, rpm))
        )
        new = np.flatnonzero(
            (d.first == tick) & (d.motor == 0) & (self.modes == "adaptive")
        )
        if len(new) and len(self.buffer) == WINDOW + 1:
            histories = np.asarray(self.buffer)
            tasks = {}
            for i in new:
                x, err = estimate(tick, histories[:, i])
                if err > 1e-12:
                    retry, loss = estimate(tick, histories[-91:, i])
                    if loss < err:
                        x, err = retry, loss
                self.residual[i] = err
                if np.isfinite(x).all() and err < 1e-11:
                    tasks[i] = (tick, x)
            apply = self.pool.map if self.pool else map
            for i, answer in zip(tasks, apply(replan, tasks.values())):
                if answer is None:
                    continue
                self.predicted[i], u = answer
                self.length[i] = len(u)
                self.schedule[i, : len(u)] = u
        idx = np.flatnonzero(self.length > 0)
        j = np.minimum((tick - d.first[idx]) // 5, self.length[idx] - 1)
        command[idx, 1:] = self.schedule[idx, j] ** 2
        return command


def run(count, seed, step=None, pool=None):
    modes = ("baseline", "adaptive")
    ctl = Adaptive(np.repeat(modes, count), pool)
    raw, tracks = simulate(
        count,
        seed,
        step,
        cases={m: (1, 0, True, 0) for m in modes},
        motor=0,
        feedback=ctl,
        descent=ctl.descent,
    )
    history = np.array(ctl.history)
    assert np.isfinite(history).all() and np.all(history[80:, :, 6] == 0)
    rows = []
    for i, r in enumerate(raw):
        contact = np.isfinite(ctl.contact[i, 0])
        end = "tilt" if ctl.abort[i] else "contact" if contact else "timeout"
        values = dict(zip(LIMITS, ctl.contact[i]))
        started = ctl.start[i] >= 0 and ctl.start[i] * DT < r["stop_s"]
        four, passed = score(values) if end == "contact" and started else (False, False)
        rows.append(
            {
                "seed": seed,
                "mode": ctl.modes[i],
                "motor": 1,
                "trial": r["trial"],
                "outcome": end,
                "approach": bool(four),
                "passed": bool(passed and values["spin_dps"] < 90),
                "alarm_s": ctl.detector.first[i] * DT
                if ctl.detector.first[i] >= 0
                else None,
                "end_s": r["stop_s"],
                "plan_steps": ctl.length[i],
                "predicted_spin": ctl.predicted[i] if ctl.length[i] else None,
                "fit_error": ctl.residual[i] if np.isfinite(ctl.residual[i]) else None,
                "peak_tilt_deg": ctl.peak[i],
                "peak_radius_m": r["peak_radius_after_8s_m"],
                "transverse_dps": ctl.transverse[i] if contact else None,
                **{k: v if contact else None for k, v in values.items()},
            }
        )
    return rows, tracks, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[18433, 56113, 97003])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("results/adaptive-motor-1"))
    ap.add_argument("--elodin", action="store_true")
    args = ap.parse_args()
    if min(args.count, args.workers) < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error("positive counts and distinct seeds required")
    step = None
    if args.elodin:
        from navigation_elodin import build

        step = build(DT)
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool,
        (args.out / "trials.csv").open("w", newline="") as f,
    ):
        for seed in args.seeds:
            batch, _, _ = run(args.count, seed, step, pool)
            if seed == args.seeds[0]:
                writer = csv.DictWriter(f, fieldnames=batch[0])
                writer.writeheader()
            writer.writerows(batch)
            f.flush()
            for mode in ["baseline", "adaptive"]:
                g = [r for r in batch if r["mode"] == mode]
                print(
                    seed,
                    mode,
                    len(g),
                    sum(r["plan_steps"] > 0 for r in g),
                    sum(r["outcome"] == "contact" for r in g),
                    sum(r["passed"] for r in g),
                    flush=True,
                )


if __name__ == "__main__":
    main()
