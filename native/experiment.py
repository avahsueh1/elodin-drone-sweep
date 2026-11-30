"""Actual Elodin systems, six_dof integration, and World.to_jax execution.

This is not the standalone model.py. Only experiment inputs, seeded gyro noise,
parameter scaling, and scoring are new; controller/motors/dynamics are upstream.
"""

from dataclasses import dataclass, field
import typing as ty

import bootstrap
import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

import config
import control
import filter
import motors
import params
import sensors
import sim as drone
import telemetry
import util

CONTROL_HZ = 300
DURATION = 6
GAIN_VALUES = [0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0]
STRENGTH_VALUES = [0.5, 0.65, 0.8, 1.0, 1.2, 1.4, 1.6]
PROFILES = {
    "pitch": np.array([[0, p, 0] for p in [0.0, 0.3, -0.2, 0.0, 0.4, -0.7]]),
    "yaw_stress": np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.1, 0.8],
            [-0.2, 0.1, -0.8],
            [0.2, -0.1, 0.8],
            [-0.2, -0.1, -0.8],
            [0.0, 0.0, 0.0],
        ]
    ),
}
GAINS = np.array([[0.4, 0.4, 2.5], [0.02, 0.02, 0.02], [0.05, 0.05, 0.01]])

TrialParams = ty.Annotated[
    jax.Array,
    el.Component("trial_params", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
TrialSeed = ty.Annotated[jax.Array, el.Component("trial_seed", el.ComponentType.U64)]
Clock = ty.Annotated[jax.Array, el.Component("trial_clock", el.ComponentType.F64)]
Envelope = ty.Annotated[
    jax.Array, el.Component("envelope", el.ComponentType(el.PrimitiveType.F64, (4,)))
]
Metrics = ty.Annotated[
    jax.Array, el.Component("metrics", el.ComponentType(el.PrimitiveType.F64, (6,)))
]


@dataclass
class Trial(el.Archetype):
    # gain multiplier, thrust multiplier, fixed throttle
    trial_params: TrialParams = field(
        default_factory=lambda: jnp.array([1.0, 1.0, 0.4])
    )
    trial_seed: TrialSeed = field(default_factory=lambda: jnp.uint64(0))
    trial_clock: Clock = field(default_factory=lambda: jnp.float64(0))
    # min height, peak tilt, latched ground crossing, latched nonfinite state
    envelope: Envelope = field(default_factory=lambda: jnp.array([10.0, 0.0, 0.0, 0.0]))
    # rate vector SSE, roll/pitch SSE, yaw SSE, samples, saturated-motor sum, ticks
    metrics: Metrics = field(default_factory=lambda: jnp.zeros(6))


def configure(substeps=3):
    angles = np.pi * np.array([0.25, -0.75, 0.75, -0.25])
    cfg = config.Config(
        control=config.Control(GAINS, np.array([4.0, 4.0, 1.0]), 0.65, 0.35, 0.1, 0.1),
        drone_glb="edu-450-v2-drone.glb",
        mass=1.0,
        inertia_diagonal=np.array([0.1, 0.1, 0.2]),
        start_pos=np.array([0.0, 0.0, 10.0]),
        start_euler_angles=np.zeros(3),
        motor_positions=util.motor_positions(angles, 0.24),
        motor_thrust_directions=np.tile([0.0, 0.0, 1.0], (4, 1)),
        motor_thrust_curve_path="./motor_thrust_curve.csv",
        frame=config.Frame.QUAD_X,
        simulation_rate=CONTROL_HZ,
        fast_loop_time_step=1 / (CONTROL_HZ * substeps),
        simulation_time=DURATION,
        sensor_noise=True,
    )
    cfg.set_as_global()
    return cfg


@el.map
def rate_control(state: control.RatePIDState, trial: TrialParams) -> motors.MotorInput:
    mv = trial[0] * jnp.sum(state * config.Config.GLOBAL.control.rate_pid_gains, axis=0)
    return jnp.concatenate([mv, trial[2:3]])


@el.map
def scale_motors(
    thrust: drone.Thrust, torque: drone.Torque, trial: TrialParams
) -> tuple[drone.Thrust, drone.Torque]:
    # Upstream motor_thrust_response recomputes these from RPM on every substep.
    return thrust * trial[1], torque * trial[1]


@el.map
def gyro_bias(
    seed: TrialSeed, tick: sensors.SensorTick, bias: sensors.GyroBias
) -> sensors.GyroBias:
    noise = sensors.Noise(seed.astype(jnp.uint32), 0, 0.001, 0.001)
    return noise.drift_bias(bias, tick, config.Config.GLOBAL.fast_loop_time_step)


@el.map
def gyro(
    seed: TrialSeed,
    tick: sensors.SensorTick,
    p: el.WorldPos,
    v: el.WorldVel,
    delay: sensors.GyroLPFDelay,
    bias: sensors.GyroBias,
) -> tuple[sensors.GyroLPFDelay, sensors.Gyro]:
    # Same body-frame measurement, covariance, and Biquad filter as upstream.
    noise = sensors.Noise(seed.astype(jnp.uint32), 0, 0.001, 0.001)
    measured = p.angular().inverse() @ v.angular()
    if config.Config.GLOBAL.sensor_noise:
        measured = noise.sample(measured, bias, tick)
    lpf = filter.BiquadLPF(
        params.INS_GYRO_FILTER, 1 / config.Config.GLOBAL.fast_loop_time_step
    )
    delay = lpf.apply(delay, measured)
    return delay, delay[2]


@el.map
def envelope(p: el.WorldPos, v: el.WorldVel, old: Envelope) -> Envelope:
    z = p.linear()[2]
    tilt = jnp.arccos(
        jnp.clip((p.angular() @ jnp.array([0.0, 0.0, 1.0]))[2], -1.0, 1.0)
    )
    finite = jnp.all(jnp.isfinite(jax.tree_util.tree_leaves(p)[0])) & jnp.all(
        jnp.isfinite(jax.tree_util.tree_leaves(v)[0])
    )
    return jnp.array(
        [
            jnp.minimum(old[0], z),
            jnp.maximum(old[1], tilt),
            jnp.maximum(old[2], z <= 0),
            jnp.maximum(old[3], ~finite),
        ]
    )


@el.map
def score(
    clock: Clock,
    target: control.AngVelSetpoint,
    rates: telemetry.BodyAngVel,
    pwm: motors.MotorPwm,
    env: Envelope,
    old: Metrics,
) -> Metrics:
    error = rates - target
    # No tracking data after ground crossing. Such trials fail on ground contact.
    count = (clock >= 1.0 - 1e-9) & (env[2] == 0) & (env[3] == 0)
    se = jnp.where(count, error**2, jnp.zeros(3))
    saturated = (pwm <= params.MOT_PWM_THST_MIN + 1.0) | (
        pwm >= params.MOT_PWM_THST_MAX - 1.0
    )
    return old + jnp.array(
        [
            se.sum(),
            se[:2].sum(),
            se[2],
            count,
            jnp.where(count, saturated.astype(jnp.float64).mean(), 0.0),
            count,
        ]
    )


@el.map
def advance(clock: Clock) -> Clock:
    return clock + 1 / CONTROL_HZ


def build(
    variant,
    profile,
    substeps=3,
    upstream_gyro=False,
    sensor_noise=True,
    rate_controller=None,
    extra_archetypes=(),
    observer=None,
    target_system=None,
    score_system=None,
    as_world=False,
    corrected_torque=False,
):
    cfg = configure(substeps)
    cfg.sensor_noise = sensor_noise
    plan = jnp.asarray(PROFILES[profile])

    @el.map
    def target(clock: Clock) -> control.AngVelSetpoint:
        index = jnp.minimum(jnp.floor(clock + 1e-9).astype(jnp.int32), len(plan) - 1)
        return plan[index]

    mixer = (
        motors.motor_input_to_pwm if variant == "before" else bootstrap.fixed_mixer()
    )
    selected_controller = rate_control if rate_controller is None else rate_controller
    selected_target = target if target_system is None else target_system
    outer = selected_target | control.rate_pid_state | selected_controller | mixer
    effectors = (
        drone.gravity
        | drone.drag
        | (
            bootstrap.corrected_motor_response()
            if corrected_torque
            else drone.motor_thrust_response
        )
        | scale_motors
        | drone.body_thrust
        | drone.apply_body_forces
    )
    measured_gyro = (
        sensors.update_gyro_noise | sensors.gyro if upstream_gyro else gyro_bias | gyro
    )
    inner = el.six_dof(
        cfg.fast_loop_time_step, effectors, integrator=el.Integrator.SemiImplicit
    )
    inner = (
        inner
        | sensors.advance_sensor_tick
        | measured_gyro
        | telemetry.telemetry
        | envelope
    )
    selected_score = score if score_system is None else score_system
    system = outer | drone.inner_loop(substeps, inner) | selected_score | advance
    if observer is not None:
        system = system | observer
    world = el.World()
    world.spawn(
        [
            el.Body(world_pos=cfg.spatial_transform, inertia=cfg.spatial_inertia),
            drone.Drone(),
            motors.Motors(),
            sensors.IMU(),
            control.AttitudeController(),
            telemetry.Telemetry(),
            Trial(),
            *extra_archetypes,
        ],
        name="drone",
    )
    if as_world:
        return world, system
    return world.to_jax(system, simulation_rate=CONTROL_HZ)


def initial_state(
    sim, trial_params, seed, euler, body_rate, velocity, height, seed_component=True
):
    quat = util.euler_to_quat(euler)
    pos = el.SpatialTransform(angular=quat, linear=jnp.array([0.0, 0.0, height]))
    vel = el.SpatialMotion(angular=quat @ body_rate, linear=velocity)
    state = sim.set(sim.state, "trial_params", "drone", trial_params)
    if seed_component:
        state = sim.set(state, "trial_seed", "drone", seed)
    state = sim.set(state, "world_pos", "drone", jax.tree_util.tree_leaves(pos)[0])
    state = sim.set(state, "world_vel", "drone", jax.tree_util.tree_leaves(vel)[0])
    state = sim.set(state, "envelope", "drone", jnp.array([height, 0.0, 0.0, 0.0]))
    return state


def make_runner(sim, ticks, seed_component=True):
    def one(*args):
        state = initial_state(sim, *args, seed_component=seed_component)
        state = jax.lax.fori_loop(0, ticks, lambda _, s: sim.step_fn(s), state)
        return (
            sim.get(state, "metrics", "drone"),
            sim.get(state, "envelope", "drone"),
            sim.get(state, "world_pos", "drone"),
            sim.get(state, "world_vel", "drone"),
        )

    return jax.jit(jax.vmap(one))


def trial_inputs(gain, strength, trial, seed):
    rng = np.random.default_rng(seed)
    n = int(np.max(trial)) + 1
    euler = rng.normal(0, np.deg2rad(3), (n, 3))
    rates = rng.normal(0, 0.15, (n, 3))
    velocity = rng.normal(0, 0.1, (n, 3))
    height = 10 + rng.normal(0, 0.2, n)
    noise_seeds = rng.integers(0, 2**32, n, dtype=np.uint64)
    return (
        np.column_stack([gain, strength, np.full(len(gain), 0.4)]),
        noise_seeds[trial],
        euler[trial],
        rates[trial],
        velocity[trial],
        height[trial],
    )
