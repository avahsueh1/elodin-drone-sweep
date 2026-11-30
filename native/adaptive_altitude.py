"""Altitude control with an online effective motor-strength estimate."""

from dataclasses import dataclass, field
import typing as ty
import experiment as ex
import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
import config
import control
import motors
import params
from altitude import Integral, Diagnostics, altitude_measurement_noise
from altitude_control import feedback, throttle_for_force
from rpm_feedback import measured_rpm
from strength_observer import update
from startup_control import braking

Estimate = ty.Annotated[
    jax.Array,
    el.Component(
        "motor_strength_observer", el.ComponentType(el.PrimitiveType.F64, (5,))
    ),
]


@dataclass
class StrengthObserver(el.Archetype):
    motor_strength_observer: Estimate = field(
        default_factory=lambda: jnp.array([1.0, 0.0, 0.0, 0.0, 0.0])
    )


def controller(rpm_noise="exact", startup_braking=0.0):
    cfg = ex.configure()
    pwm, thrust, _, rpm = cfg.thrust_curve()
    k = float(np.linalg.lstsq(rpm[:, None] ** 2, thrust, rcond=None)[0][0])
    mass = cfg.mass

    @el.map
    def regulate(
        state: control.RatePIDState,
        pos: el.WorldPos,
        vel: el.WorldVel,
        old: Integral,
        clock: ex.Clock,
        seed: ex.TrialSeed,
        motor_rpm: motors.MotorRpm,
        observer: Estimate,
    ) -> tuple[motors.MotorInput, Integral, Diagnostics, Estimate]:
        noise = altitude_measurement_noise(seed, clock)
        height = pos.linear()[2] + noise[0]
        speed = vel.linear()[2] + noise[1]
        vertical = (pos.angular() @ jnp.array([0.0, 0.0, 1.0]))[2]
        observed_rpm = measured_rpm(motor_rpm, seed, clock, rpm_noise)
        observer = update(
            observer, observed_rpm, speed, vertical, clock, k, mass, xp=jnp
        )
        effective_k = k * observer[0]
        acceleration, integral = feedback(height, speed, old, 1 / 300, jnp)
        acceleration = braking(acceleration, speed, clock, startup_braking, jnp)
        force = mass * (9.81 + acceleration) / jnp.maximum(vertical, 0.3)
        weight = jnp.clip((1 - clock) / 0.5, 0.0, 1.0)
        desired = jnp.sqrt(force / (4 * effective_k))
        measured = jnp.sqrt(jnp.mean(observed_rpm**2))
        requested = jnp.maximum(0.0, desired + 4.0 * weight * (desired - measured))
        force = 4 * effective_k * requested**2
        throttle = throttle_for_force(
            force,
            effective_k,
            pwm,
            rpm,
            params.MOT_PWM_THST_MIN,
            params.MOT_PWM_THST_MAX,
            cfg.control.motor_thrust_exponent,
            jnp,
        )
        mv = jnp.sum(state * config.Config.GLOBAL.control.rate_pid_gains, axis=0)
        return (
            jnp.concatenate([mv, jnp.reshape(throttle, (1,))]),
            integral,
            jnp.array([throttle, force, integral]),
            observer,
        )

    return regulate
