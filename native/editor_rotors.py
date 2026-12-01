"""Record the unchanged nominal flight, then a high-rate rotor visual replay.

Flight/control remain 900/300 Hz. The 12 kHz database is presentation sampling,
not new dynamics: interpolate recorded pose/RPM and integrate that RPM exactly.
"""

import argparse
import hashlib
import json
import subprocess
import typing as ty
from dataclasses import dataclass, field
from pathlib import Path

import elodin as el
import experiment as ex
import jax
import jax.numpy as jnp
import numpy as np
import util
from altitude import Altitude, controller
from editor_maneuver import Demo, Heading, Height, Target
from maneuver import build
from maneuver_plan import make_plan, trajectory
from recovery import metrics
from rotor_phase import VISUAL_HZ, sample_pose, sample_rotors


def component(name, shape):
    return ty.Annotated[
        jax.Array, el.Component(name, el.ComponentType(el.PrimitiveType.F64, shape))
    ]


Pose = component("display_pose", (7,))
Rpm = component("display_rpm", (4,))
Phase = component("rotor_degrees", (4,))
Time = component("simulation_seconds", ())
Index = ty.Annotated[jax.Array, el.Component("display_index", el.ComponentType.U64)]


@dataclass
class Replay(el.Archetype):
    display_pose: Pose = field(
        default_factory=lambda: jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 10.0])
    )
    display_rpm: Rpm = field(default_factory=lambda: jnp.zeros(4))
    rotor_degrees: Phase = field(default_factory=lambda: jnp.zeros(4))
    simulation_seconds: Time = field(default_factory=lambda: jnp.float64(0))
    display_index: Index = field(default_factory=lambda: jnp.uint64(0))
    demo_heading: Heading = field(default_factory=lambda: jnp.float64(0))
    demo_target: Target = field(default_factory=lambda: jnp.float64(0))
    demo_height: Height = field(default_factory=lambda: jnp.float64(10))


def physics(out):
    plan = make_plan(90, max_acceleration=0.25 * 0.41332141725746246)
    regulator, _ = controller(startup_gain=4.0)
    world, system = build(
        plan,
        "after",
        rate_controller=regulator,
        extra_archetypes=[Altitude(), Demo()],
        yaw_lead=1.2,
        as_world=True,
    )
    reference = jnp.asarray(trajectory(plan, np.arange(round(plan.end * 300)) / 300))

    @el.map
    def observe(clock: ex.Clock, pos: el.WorldPos) -> tuple[Heading, Target, Height]:
        index = jnp.minimum(jnp.rint(clock * 300).astype(jnp.int32), len(reference) - 1)
        return (
            util.quat_to_euler(pos.angular())[2] * 180 / jnp.pi,
            reference[index, 0] * 180 / jnp.pi,
            pos.linear()[2],
        )

    ticks = round(plan.end * 300)
    execution = world.build(
        system | observe,
        simulation_rate=300.0,
        telemetry_rate=300.0,
        max_ticks=ticks,
        db_path=str(out / "physics-db"),
        backend="jax",
    )
    execution.run(ticks)
    history = execution.history(
        [
            "drone.maneuver_sample",
            "drone.world_vel",
            "drone.height_control",
            "drone.motor_rpm",
            "drone.world_pos",
        ]
    )
    sample, velocity, control, rpm, pose = [
        np.stack(history[k].to_list())
        for k in [
            "drone.maneuver_sample",
            "drone.world_vel",
            "drone.height_control",
            "drone.motor_rpm",
            "drone.world_pos",
        ]
    ]
    trace = np.column_stack([sample, velocity[:, -1], control, rpm])
    times = np.arange(len(rpm)) / 300
    np.savez_compressed(out / "physics.npz", time=times, rpm=rpm, pose=pose, trace=trace)
    previous = np.load("results/editor-maneuver/trace.npz")["trace"]
    print("LEGACY MAX DIFF BY COLUMN", np.max(np.abs(trace - previous), axis=0).tolist(), flush=True)
    np.testing.assert_allclose(
        trace,
        np.load("results/editor-maneuver/trace.npz")["trace"],
        atol=1e-8,
        rtol=1e-8,
    )
    result = metrics(plan, trace)
    assert result["passed"]
    times = np.arange(len(rpm)) / 300
    np.savez_compressed(
        out / "physics.npz", time=times, rpm=rpm, pose=pose, trace=trace
    )
    return plan, times, rpm, pose, trace, result


def write_replay(out, name, plan, times, rpm, pose, trace, start, end, playback):
    query = start + np.arange(round((end - start) * VISUAL_HZ) + 1) / VISUAL_HZ
    query = np.minimum(query, times[-1])
    speed, phase = sample_rotors(times, rpm, query)
    positions = sample_pose(times, pose, query)
    headings = np.interp(query, times, np.degrees(np.unwrap(trace[:, 3])))
    targets = np.degrees(trajectory(plan, query)[:, 0])
    # Independently differentiate phase: every interval must equal average RPM.
    expected = (
        6
        * (speed[:-1] + speed[1:])
        / 2
        * np.diff(query)[:, None]
        * np.array([1, 1, -1, -1])
    )
    np.testing.assert_allclose(np.diff(phase, axis=0), expected, atol=2e-8, rtol=1e-7)
    max_step = float(np.abs(np.diff(phase, axis=0)).max())
    assert max_step < 15, max_step
    arrays = [
        jnp.asarray(x) for x in [positions, speed, phase, query, headings, targets]
    ]
    p, r, a, t, h, target = arrays
    world = el.World()
    world.spawn(
        [Replay(p[0], r[0], a[0], t[0], jnp.uint64(0), h[0], target[0], p[0, -1])],
        name="drone",
    )

    @el.map
    def replay(
        index: Index,
    ) -> tuple[Index, Pose, Rpm, Phase, Time, Heading, Target, Height]:
        i = jnp.minimum(index + 1, len(query) - 1)
        return i, p[i], r[i], a[i], t[i], h[i], target[i], p[i, -1]

    world.schematic(Path("native/editor_rotors.kdl").read_text(), "rotors.kdl")
    execution = world.build(
        replay,
        simulation_rate=float(VISUAL_HZ),
        telemetry_rate=float(VISUAL_HZ),
        default_playback_speed=playback,
        max_ticks=len(query) - 1,
        db_path=str(out / name),
        backend="jax",
    )
    execution.run(len(query) - 1)
    return {
        "samples": len(query),
        "start_sim_seconds": start,
        "end_sim_seconds": end,
        "visual_hz": VISUAL_HZ,
        "default_playback_speed": playback,
        "max_degrees_per_visual_sample": max_step,
        "rpm_range": [float(speed.min()), float(speed.max())],
        "revolutions_each": ((phase[-1] - phase[0]) / 360).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/editor-rotors"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan, times, rpm, pose, trace, scores = physics(args.out)
    recordings = {}
    for name, start, end, playback in [
        ("db", 0.0, times[-1], 1.0),
        ("slow-db", 12.0, 12.2, 0.01),
    ]:
        print("Writing", name, flush=True)
        recordings[name] = write_replay(
            args.out, name, plan, times, rpm, pose, trace, start, end, playback
        )
    result = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "unchanged_nominal_flight_verified": True,
        "metrics": scores,
        "recordings": recordings,
        "physics_sha256": hashlib.sha256(
            (args.out / "physics.npz").read_bytes()
        ).hexdigest(),
        "note": "12 kHz interpolated visual replay of unchanged 900 Hz dynamics/300 Hz controls, not a new physics simulation.",
    }
    (args.out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
