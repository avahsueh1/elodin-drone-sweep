"""SDK-independent, rest-to-rest yaw trajectory and mission scoring."""

from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Plan:
    angle_deg: float = 90.0
    requested_duration: float = 2.0
    duration: float = 0.0
    max_rate: float = 0.4
    max_acceleration: float = 0.1
    settle: float = 5.0
    start: float = 1.0
    hz: int = 300

    @property
    def return_start(self):
        return self.start + self.duration + self.settle

    @property
    def end(self):
        return self.return_start + self.duration + self.settle

    def metadata(self):
        return dict(
            **asdict(self),
            return_start=self.return_start,
            end=self.end,
            duration_extended=self.duration > self.requested_duration,
        )


def make_plan(
    angle_deg=90.0,
    requested_duration=2.0,
    max_rate=0.4,
    max_acceleration=0.1,
    settle=5.0,
    hz=300,
):
    values = [angle_deg, requested_duration, max_rate, max_acceleration, settle]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Inputs must be finite")
    if not 0 < abs(angle_deg) < 180:
        raise ValueError(
            "First milestone supports nonzero turns smaller than 180 degrees"
        )
    if min(requested_duration, max_rate, max_acceleration) <= 0 or settle < 1:
        raise ValueError(
            "Positive limits/duration and at least one second settling required"
        )
    if not isinstance(hz, int) or hz <= 0:
        raise ValueError("hz must be a positive integer")
    distance = abs(math.radians(angle_deg))
    # Exact maxima of the quintic: max q'=15/8; max |q''|=10/sqrt(3).
    duration = max(
        requested_duration,
        1.875 * distance / max_rate,
        math.sqrt((10 / math.sqrt(3)) * distance / max_acceleration),
    )
    duration = math.ceil(duration * hz) / hz
    return Plan(
        angle_deg,
        requested_duration,
        duration,
        max_rate,
        max_acceleration,
        settle,
        1.0,
        hz,
    )


def trajectory(plan, time, abrupt=False):
    time = np.asarray(time, dtype=float)
    angle = math.radians(plan.angle_deg)

    def leg(start):
        s = np.clip((time - start) / plan.duration, 0, 1)
        q = 10 * s**3 - 15 * s**4 + 6 * s**5
        v = (30 * s**2 - 60 * s**3 + 30 * s**4) / plan.duration
        a = (60 * s - 180 * s**2 + 120 * s**3) / plan.duration**2
        return np.stack([q, v, a], axis=-1)

    if abrupt:
        heading = angle * (
            (time >= plan.start).astype(float)
            - (time >= plan.return_start).astype(float)
        )
        return np.stack([heading, np.zeros_like(time), np.zeros_like(time)], axis=-1)
    return angle * (leg(plan.start) - leg(plan.return_start))


def score(plan, trace):
    # Columns: elapsed time, roll, pitch, yaw, body rates xyz, height, PWM x4,
    # latched min height, peak tilt, ground, nonfinite. All post-step samples.
    t, yaw, rate = trace[:, 0], np.unwrap(trace[:, 3]), trace[:, 6]
    angle = math.radians(plan.angle_deg)

    def hold(start, target):
        mask = (t > start + 1e-8) & (t <= start + plan.settle + 1e-8)
        tt = t[mask]
        error = np.abs(
            np.arctan2(np.sin(yaw[mask] - target), np.cos(yaw[mask] - target))
        )
        good = (error <= math.radians(5)) & (np.abs(rate[mask]) <= 0.05)
        tail = tt > start + plan.settle - 1 + 1e-8
        assert tail.sum() == plan.hz
        # Earliest point after which both tolerances remain satisfied through hold end.
        persistent = np.logical_and.accumulate(good[::-1])[::-1]
        first = np.flatnonzero(persistent)
        return dict(
            passed=bool(good[tail].all()),
            final_error_deg=float(np.degrees(error[-1])),
            final_yaw_rate=float(rate[mask][-1]),
            settling_seconds=float(tt[first[0]] - start) if len(first) else None,
            final_second_peak_error_deg=float(np.degrees(error[tail].max())),
        )

    outbound = hold(plan.start + plan.duration, angle)
    returned = hold(plan.return_start + plan.duration, 0.0)
    env = trace[-1, -4:]
    envelope_ok = bool(
        env[2] == 0
        and env[3] == 0
        and env[1] <= math.radians(15)
        and np.max(np.abs(rate)) <= 0.8
    )
    return dict(
        passed=bool(outbound["passed"] and returned["passed"] and envelope_ok),
        outbound=outbound,
        returned=returned,
        envelope_ok=envelope_ok,
        peak_yaw_rate=float(np.max(np.abs(rate))),
        peak_tilt_deg=float(np.degrees(env[1])),
        min_height=float(env[0]),
        final_height=float(trace[-1, 7]),
        planned_heading_rms_deg=float(
            np.degrees(np.sqrt(np.mean((yaw - trajectory(plan, t)[:, 0]) ** 2)))
        ),
    )
