"""Record a representative GPS recovery in the Elodin editor."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
from elodin import ui

Frame = Annotated[jax.Array, el.Component("frame", el.ComponentType.F64)]
Radius = Annotated[jax.Array, el.Component("radius", el.ComponentType.F64)]
Fix = Annotated[jax.Array, el.Component("gps_valid", el.ComponentType.F64)]


@dataclass
class Replay(el.Archetype):
    frame: Frame = field(default_factory=lambda: jnp.float64(0))
    radius: Radius = field(default_factory=lambda: jnp.float64(0))
    gps_valid: Fix = field(default_factory=lambda: jnp.float64(1))


def main():
    out = Path("results/resilience")
    meta = json.loads((out / "metadata.json").read_text())
    n = meta["count"]
    start = list(meta["cases"]).index("bridge8") * n
    data = np.load(out / "tracks.npz")["tracks"][:, start : start + n]
    peaks = np.linalg.norm(data[80:, :, :2], axis=2).max(axis=0)
    trial = int(np.argsort(peaks)[n // 2])
    poses = data[:, trial][:, [4, 5, 6, 3, 0, 1, 2]]
    frames = jnp.asarray(poses)

    @el.map
    def replay(
        frame: Frame, pos: el.WorldPos
    ) -> tuple[Frame, el.WorldPos, Radius, Fix]:
        row = frames[frame.astype(jnp.int32)]
        transform = el.SpatialTransform(angular=el.Quaternion(row[:4]), linear=row[4:])
        return (
            frame + 1.0,
            transform,
            jnp.linalg.norm(row[4:6]),
            jnp.where((frame >= 80) & (frame < 160), 0.0, 1.0),
        )

    world = el.World()
    world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    angular=el.Quaternion(frames[0, :4]), linear=frames[0, 4:]
                )
            ),
            Replay(frame=jnp.float64(1), radius=jnp.linalg.norm(frames[0, 4:6])),
        ],
        name="drone",
    )
    world.schematic(
        ui.schematic(
            ui.hsplit(
                ui.viewport(
                    name="Eight seconds without GPS",
                    pos="drone.world_pos + (0,0,0,0, 2,-3,2)",
                    look_at="drone.world_pos",
                    show_grid=True,
                    active=True,
                ),
                ui.vsplit(
                    ui.graph("drone.radius", name="Horizontal error (m)"),
                    ui.graph("drone.gps_valid", name="GPS available"),
                    share=0.32,
                ),
                name="Inertial recovery",
            ),
            ui.object_3d("drone.world_pos", mesh=ui.glb("edu-450-v2-drone.glb")),
        ),
        "recovery.kdl",
    )
    run = world.build(
        replay,
        simulation_rate=10.0,
        telemetry_rate=10.0,
        max_ticks=len(poses) - 1,
        db_path=str(out / "db"),
        backend="jax",
    )
    run.run(len(poses) - 1)
    actual = np.stack(run.history(["drone.world_pos"])["drone.world_pos"].to_list())
    np.testing.assert_allclose(actual, poses, rtol=0, atol=1e-9)
    result = {
        "case": "bridge8",
        "trial": trial,
        "frames": len(actual),
        "max_abs_error": float(abs(actual - poses).max()),
    }
    print(result)
    (out / "verification.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
