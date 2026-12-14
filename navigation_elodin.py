"""Elodin rigid-body backend for navigation.py, with a NumPy outer loop."""
from dataclasses import dataclass, field
from typing import Annotated

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

from model import INERTIA, rotate

Wrench = Annotated[jax.Array, el.Component("nav_wrench", el.ComponentType(el.PrimitiveType.F64, (6,)))]


@dataclass
class Input(el.Archetype):
    nav_wrench: Wrench = field(default_factory=lambda: jnp.zeros(6))


@el.map
def apply(w: Wrench, p: el.WorldPos, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=w[3:], torque=p.angular() @ w[:3])


def build(dt):
    world = el.World()
    inertia = el.SpatialInertia(mass=1.0, inertia=jnp.array(INERTIA))
    world.spawn([el.Body(inertia=inertia), Input()], name="quad")
    system = el.six_dof(dt, apply, integrator=el.Integrator.SemiImplicit)
    sim = world.to_jax(system, simulation_rate=1 / dt)

    def one(pos, vel, wrench):
        state = sim.set(sim.state, "world_pos", "quad", pos)
        state = sim.set(state, "world_vel", "quad", vel)
        state = sim.set(state, "nav_wrench", "quad", wrench)
        state = sim.step_fn(state)
        return sim.get(state, "world_pos", "quad"), sim.get(state, "world_vel", "quad")

    batch = jax.jit(jax.vmap(one))

    def step(p, v, q, omega, torque, force):
        pos, vel = batch(np.column_stack((q[:, [1, 2, 3, 0]], p)),
                         np.column_stack((rotate(q, omega), v)),
                         np.column_stack((torque, force)))
        pos, vel = np.asarray(pos), np.asarray(vel)
        q = pos[:, [3, 0, 1, 2]]
        inverse = q.copy()
        inverse[:, 1:] *= -1
        return pos[:, 4:], vel[:, 3:], q, rotate(inverse, vel[:, :3])

    return step
