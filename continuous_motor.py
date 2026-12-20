"""Motor 1 benchmark, simulation only. Optimize at detection and throughout descent."""

import argparse
import csv
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from adaptive_motor import WINDOW, estimate
from adaptive_motor import replan as original
from fixed_feedback import HIGH, LOW, Track, policies
from fixed_feedback import step as propagate
from landing import LIMITS, score
from model import KT
from navigation import ALLOCATE, DT
from resilience import simulate


@lru_cache(maxsize=3)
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
    o.subject_to(c.sum1(X[7:9, :] ** 2) < 0.356)
    o.subject_to(X[2, :-1] > 0)
    o.subject_to(X[2, -1] == -0.0015)
    radius = c.sumsqr(X[:2, -1])
    o.subject_to(radius <= 0.72**2)
    o.subject_to(c.sumsqr(X[3:5, -1]) <= 0.40**2)
    o.subject_to(c.sumsqr(X[7:9, -1]) <= 0.078**2)
    o.subject_to(X[5, -1] == -0.38)
    # Favor a smaller miss distance when spin has margin.
    excess = o.variable()
    spin = X[12, -1] ** 2
    o.subject_to(excess >= spin - np.deg2rad(88.0) ** 2)
    o.subject_to(excess >= 0)
    o.minimize(
        excess
        + 0.01 * spin
        + 0.012 * radius
        + 0.0002 * c.sumsqr(X[10:12, -1])
        + 0.000004 * c.sumsqr(U[:, 1:] - U[:, :-1])
    )
    template = json.loads(Path(__file__).with_name("heading_guess.json").read_text())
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
            "ipopt.max_iter": 85,
            "ipopt.tol": 2e-6,
            "ipopt.sb": "yes",
        },
    )
    return o, start, alarm, U, spin


def heading_plan(inputs):
    tick, x = inputs
    best = None
    for n in (69, 72):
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
        if spin < 89.5:
            break
    return best


MODES = ("once", "rolling", "oriented_once", "oriented_rolling")


def solve_pair(task):
    oriented, tick, x = task
    return (heading_plan if oriented else original)((tick, x))


def fit(tick, samples):
    try:
        x, err = estimate(tick, samples)
        if np.isfinite(err) and np.isfinite(x).all():
            return x, err
    except np.linalg.LinAlgError:
        pass
    return np.zeros(16), np.inf


def initialize(tick, readings):
    state, err = fit(tick, readings)
    if err > 1e-12:
        alt, loss = fit(tick, readings[-91:])
        if loss < err:
            state, err = alt, loss
    if err >= 1e-11 and abs(readings[-1, 9]) > 0.5:
        for length in (161, 126, 196):
            alt, loss = fit(tick, readings[-length:])
            if loss < err:
                state, err = alt, loss
            if err < 1e-12:
                break
    return state, err


class Rolling(Track):
    def __init__(self, count, pool=None):
        modes = np.repeat(MODES, count)
        fixed = policies()["feedback"]
        super().__init__(modes, dict.fromkeys(MODES, fixed))
        self.count = count
        self.pool = pool
        self.buffer = deque(maxlen=WINDOW + 1)
        self.oriented = np.char.startswith(modes, "oriented")
        self.rolling = np.char.endswith(modes, "rolling")
        n = len(modes)
        self.u = np.zeros((n, 75, 3))
        self.length = np.zeros(n, int)
        self.forecast = np.zeros((n, 16))
        self.fit = np.full(n, np.nan)
        self.updates = np.zeros(n, int)
        self.changes = np.zeros(n)
        self.bias = np.zeros((n, 2))
        self.prev_xy = None
        self.cache = {}

    def at_alarm(self, tick, indices):
        # Within each pair the telemetry is identical through detection.
        records = np.asarray(self.buffer)
        work = {}
        for i in indices:
            j = i + self.count
            assert np.array_equal(records[:, i], records[:, j])
            x, residual = initialize(tick, records[:, i])
            self.fit[[i, j]] = residual
            if np.isfinite(x).all() and residual < 1e-11:
                work[i] = (bool(self.oriented[i]), tick, x)
        apply = self.pool.map if self.pool else map
        pending = {i: task for i, task in work.items() if i not in self.cache}
        for i, res in zip(pending, apply(solve_pair, pending.values())):
            self.cache[i] = (pending[i], res)
        for i, task in work.items():
            saved, result = self.cache[i]
            assert saved[:2] == task[:2] and np.array_equal(saved[2], task[2])
            if result is None:
                continue
            _, plan = result
            pair = [i, i + self.count]
            self.forecast[pair] = task[2]
            self.length[pair] = len(plan)
            self.u[pair, : len(plan)] = plan

    def __call__(self, tick, demand, gyro, rpm, xy, vel, qhat, integral):
        # Fixed heading setpoint throughout healthy hover. No alarm time input.
        d = self.detector
        h = self.oriented & (d.first < 0)
        if h.any():
            err = np.deg2rad(145) - 2 * np.arctan2(qhat[h, 3], qhat[h, 0])
            request = np.clip(0.28 * err - 0.44 * gyro[h, 2], -0.073, 0.073)
            demand[h] += (request + 0.12 * gyro[h, 2])[:, None] * ALLOCATE[3]
        command = super().__call__(tick, demand, gyro, rpm, xy, vel, qhat, integral)
        self.buffer.append(
            np.column_stack((xy, self.height, vel, self.vz, qhat, gyro, rpm))
        )
        new = np.flatnonzero((d.first == tick) & (d.motor == 0) & ~self.rolling)
        if len(new) and len(self.buffer) == WINDOW + 1:
            self.at_alarm(tick, new)
        active = np.flatnonzero(self.length > 0)
        if len(active):
            self.follow(tick, active, command, rpm, xy, vel)
        self.prev_xy = xy + DT * vel
        return command

    def follow(self, tick, idx, command, rpm, xy, vel):
        # Propagate attitude and rates from the fitted state, with fresh
        # altitude, vertical speed, RPM and horizontal position corrections.
        age = tick - self.detector.first[idx]
        self.forecast[idx, 2] = self.height[idx]
        self.forecast[idx, 5] = self.vz[idx]
        self.forecast[idx, 13:] = rpm[idx, 1:] * np.sqrt(KT)
        if tick % 20 == 0 and self.prev_xy is not None:
            # Undo the stock GPS fusion step to obtain the new fix only.
            fix = self.prev_xy[idx] + (xy[idx] - self.prev_xy[idx]) / 0.35
            self.bias[idx] += 0.05 * (fix - self.forecast[idx, :2] - self.bias[idx])
        due = (
            (age > 0)
            & (age % 15 == 0)
            & (age < 5 * self.length[idx])
            & self.rolling[idx]
        )
        for i, offset in zip(idx[due], age[due] // 5):
            state = self.forecast[i].copy()
            state[:2] += self.bias[i]
            tail = self.u[i, offset : self.length[i]]
            updated = revise(tick, state, tail, self.oriented[i])
            self.updates[i] += 1
            self.changes[i] += np.linalg.norm(updated - tail)
            tail[:] = updated
        u = self.u[idx, np.minimum(age // 5, self.length[idx] - 1)]
        command[idx, 1:] = u**2
        self.forecast[idx] = propagate(
            self.forecast[idx], u, np.full(len(idx), tick * DT), 0
        )


@lru_cache(maxsize=80)
def horizon(n):
    """Roll out the remaining flight and differentiate its terminal state."""
    import casadi as c

    from plan_fixed import build

    f = build([1, 2, 3])
    t = c.MX.sym("t")
    state = c.MX.sym("x", 16)
    inputs = c.MX.sym("u", 3, n)
    path = f.mapaccum(n)(state, inputs, t + 0.05 * np.arange(n)[None, :])
    end = path[[0, 1, 2, 3, 4, 5, 7, 8, 12], -1]
    tilt = c.mmax(c.sum1(path[7:9, :] ** 2))
    pred = c.Function("pred", [state, inputs, t], [end, tilt])
    jac = c.Function("linearize", [state, inputs, t], [end, c.jacobian(end, inputs)])
    return pred, jac


def revise(tick, state, tail, oriented):
    """Take a damped Gauss-Newton step over all remaining motor commands."""
    pred, linearize = horizon(len(tail))
    time = tick * DT + 1e-6
    end, jac = linearize(state, tail.T, time)
    y = np.asarray(end).ravel()
    J = np.asarray(jac)
    # Drive radius inward, seek a gentler flare, preserve the tilt/velocity
    # margins and reduce spin where possible. Height has little tolerance.
    target = y.copy()
    target[:2] *= min(
        1, (0.66 if oriented else 0.79) / max(np.linalg.norm(y[:2]), 1e-9)
    )
    target[2] = -0.0015
    target[3:5] *= min(1, 0.475 / max(np.linalg.norm(y[3:5]), 1e-9))
    target[6:8] *= min(1, 0.0845 / max(np.linalg.norm(y[6:8]), 1e-9))
    target[5] = -0.36 if oriented else -0.465
    target[8] = min(y[8], np.deg2rad(89.8))
    w = np.array([1, 1, 12000, 10, 10, 10, 160, 160, 8])
    # Allow less movement near saturation. Solve the small dual system
    # instead of inverting a matrix with one row per remaining input.
    u = tail.ravel()
    free = np.minimum(HIGH - u, u - LOW)
    scale = np.minimum(0.25, np.maximum(0.0001, free))
    A = J * w[:, None] * scale
    err = w * (target - y)
    delta = scale * (A.T @ np.linalg.solve(A @ A.T + 0.02 * np.eye(len(y)), err))
    delta = np.clip(delta, -0.8 * free, 0.8 * free)
    cost = err @ err
    for factor in (1.0, 0.25, 0.0625):
        candidate = np.clip(u + factor * delta, LOW, HIGH).reshape(tail.shape)
        last, tilt = pred(state, candidate.T, time)
        e = w * (target - np.asarray(last).ravel())
        if float(tilt) < 0.369 and e @ e < cost:
            return candidate
    return tail.copy()


def run(count, seed, step=None, pool=None, cache=None):
    modes = MODES
    ctl = Rolling(count, pool)
    if cache is not None:
        ctl.cache = cache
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
                "updates": ctl.updates[i],
                "variation": ctl.changes[i],
                "fit_error": ctl.fit[i] if np.isfinite(ctl.fit[i]) else None,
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
    ap.add_argument("--out", type=Path, default=Path("results/continuous-motor-1"))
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
            for mode in MODES:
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
