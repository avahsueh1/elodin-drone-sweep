"""Run the actual maneuver systems and write an Elodin editor recording."""

import argparse
from dataclasses import dataclass, field
import importlib.metadata
import json
from pathlib import Path
import typing as ty

import experiment as ex
import elodin as el
import elodin.ui as ui
import jax
import jax.numpy as jnp
import numpy as np
import util
from altitude import Altitude, controller
from maneuver import build
from maneuver_plan import make_plan, trajectory
from recovery import metrics

Heading = ty.Annotated[jax.Array, el.Component("demo_heading", el.ComponentType.F64)]
Target = ty.Annotated[jax.Array, el.Component("demo_target", el.ComponentType.F64)]
Height = ty.Annotated[jax.Array, el.Component("demo_height", el.ComponentType.F64)]


@dataclass
class Demo(el.Archetype):
    demo_heading: Heading = field(default_factory=lambda: jnp.float64(0))
    demo_target: Target = field(default_factory=lambda: jnp.float64(0))
    demo_height: Height = field(default_factory=lambda: jnp.float64(10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-dir", default="results/editor-maneuver/db")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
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
        tick = jnp.minimum(jnp.rint(clock * 300).astype(jnp.int32), len(reference) - 1)
        return (
            util.quat_to_euler(pos.angular())[2] * 180 / jnp.pi,
            reference[tick, 0] * 180 / jnp.pi,
            pos.linear()[2],
        )

    system = system | observe
    schematic = ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="90 degree turn and return",
                pos="drone.world_pos + (0,0,0,0, 1.5,-2.3,1.7)",
                look_at="drone.world_pos",
                show_grid=True,
                active=True,
            ),
            ui.vsplit(
                ui.graph(
                    "drone.demo_heading, drone.demo_target",
                    name="Yaw: actual and planned (degrees)",
                ),
                ui.graph("drone.demo_height", name="Altitude (m), target 10 m"),
                share=0.32,
            ),
            name="Drone maneuver",
        ),
        ui.object_3d("drone.world_pos", mesh=ui.glb("edu-450-v2-drone.glb")),
        ui.vector_arrow(
            "(1,0,0)",
            origin="drone.world_pos",
            scale=0.65,
            name="Forward",
            body_frame=True,
        ),
        theme=ui.theme(mode="dark", scheme="default"),
    )
    world.schematic(schematic, "maneuver.kdl")
    ticks = round(plan.end * 300)
    if args.live:
        world.run(
            system,
            simulation_rate=300.0,
            telemetry_rate=300.0,
            max_ticks=ticks,
            generate_real_time=True,
            interactive=False,
            db_path=args.db_dir,
            backend="jax",
        )
        return
    execution = world.build(
        system,
        simulation_rate=300.0,
        telemetry_rate=300.0,
        max_ticks=ticks,
        db_path=args.db_dir,
        backend="jax",
    )
    execution.run(ticks)
    history = execution.history(
        [
            "drone.maneuver_sample",
            "drone.world_vel",
            "drone.height_control",
            "drone.motor_rpm",
        ]
    )
    sample = np.stack(history["drone.maneuver_sample"].to_list())
    velocity = np.stack(history["drone.world_vel"].to_list())
    height_control = np.stack(history["drone.height_control"].to_list())
    rpm = np.stack(history["drone.motor_rpm"].to_list())
    trace = np.column_stack([sample, velocity[:, -1], height_control, rpm])
    out = Path(args.db_dir).parent
    np.savez_compressed(out / "trace.npz", trace=trace)
    result = dict(
        elodin=importlib.metadata.version("elodin"),
        model="Nominal motors; stopped start; no sensor noise; corrected mixer; startup gain 4; yaw lead 1.2 seconds",
        duration=plan.end,
        samples=len(trace),
        metrics=metrics(plan, trace),
    )
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    assert result["metrics"]["passed"]


if __name__ == "__main__":
    main()
