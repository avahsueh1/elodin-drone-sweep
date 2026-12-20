"""Score the first simulated ground crossing following a persistent rotor loss."""

import argparse
import csv
from pathlib import Path

import numpy as np

from navigation import DT
from resilience import simulate
from rotor_out import Recovery

MODES = ("constant", "flare", "late", "early")
LIMITS = {
    "sink_mps": 0.5,
    "lateral_mps": 0.5,
    "radius_m": 1.0,
    "tilt_deg": 10.0,
    "spin_dps": 90.0,
}


def score(values):
    approach = all(0 <= values[k] <= v for k, v in LIMITS.items() if k != "spin_dps")
    return approach, approach and 0 <= values["spin_dps"] <= LIMITS["spin_dps"]


class Landing(Recovery):
    def __init__(self, modes):
        super().__init__(np.where(modes == "late", "delay50", "recovery"))
        self.wait = np.where(modes == "early", 150, 450)
        self.flare = modes != "constant"
        self.start = np.full(len(modes), -1)
        self.contact = np.full((len(modes), 5), np.nan)
        self.abort = np.zeros(len(modes), bool)

    def descent(self, tick, vertical, height, vz, qhat):
        # Only the alarm and estimated attitude trigger the mode switch.
        alarm = self.detector.first
        up = 1 - 2 * (qhat[:, 1] ** 2 + qhat[:, 2] ** 2)
        ready = (
            (alarm >= 0)
            & (tick >= alarm + self.delay + self.wait)
            & (up >= np.cos(np.deg2rad(20)))
        )
        self.start[(self.start < 0) & ready] = tick
        target = np.where(self.flare, np.clip(0.30 + 0.8 * height, 0.3, 1.45), 1.45)
        return np.where(
            self.start >= 0, 9.81 + np.clip(4 * (-target - vz), -2, 2), vertical
        )

    def record(self, tick, w, v, p, q, rotor, live):
        # Record true motion only for scoring, before the simulator freezes a trial.
        tilt = np.degrees(
            np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1))
        )
        self.abort |= live & (tilt > 75)
        hit = live & (p[:, 2] <= 0)
        self.contact[hit] = np.column_stack(
            (
                -v[hit, 2],
                np.linalg.norm(v[hit, :2], axis=1),
                np.linalg.norm(p[hit, :2], axis=1),
                tilt[hit],
                np.abs(np.degrees(w[hit, 2])),
            )
        )
        super().record(tick, w, v, p, q, rotor, live)


def study(count, seed, step=None, *, strategies=MODES, factory=Landing):
    cases = {f"{m}_m{i + 1}": (1, 0, True, 0) for m in strategies for i in range(4)}
    motor = np.tile(np.repeat(np.arange(4), count), len(strategies))
    modes = np.repeat(strategies, 4 * count)
    controller = factory(modes)
    raw, tracks = simulate(
        count,
        seed,
        step,
        cases=cases,
        motor=motor,
        feedback=controller,
        descent=controller.descent,
        moment_offset=getattr(controller, "moment_offset", None),
        yaw_torque=getattr(controller, "yaw_torque", None),
        yaw_drag=getattr(controller, "yaw_drag", None),
    )
    rows = []
    for i, r in enumerate(raw):
        hit = np.isfinite(controller.contact[i, 0])
        end = "tilt" if controller.abort[i] else "contact" if hit else "timeout"
        values = dict(zip(LIMITS, controller.contact[i]))
        started = controller.start[i] >= 0 and controller.start[i] * DT < r["stop_s"]
        approach, passed = (
            score(values) if end == "contact" and started else (False, False)
        )
        rows.append(
            {
                "mode": modes[i],
                "motor": motor[i] + 1,
                "trial": r["trial"],
                "outcome": end,
                "approach": approach,
                "passed": passed,
                "alarm_s": controller.detector.first[i] * DT
                if controller.detector.first[i] >= 0
                else None,
                "start_s": controller.start[i] * DT if started else None,
                "end_s": r["stop_s"],
                "peak_radius_m": r["peak_radius_after_8s_m"],
                **{k: v if hit else None for k, v in values.items()},
            }
        )
    return rows, tracks, np.array(controller.history)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=314159)
    p.add_argument("--elodin", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/emergency-landing"))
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
