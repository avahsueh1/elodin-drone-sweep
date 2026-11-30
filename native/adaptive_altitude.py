"""Altitude control with an online effective motor-strength estimate."""

import typing as ty
from dataclasses import dataclass, field

import config
import control
import elodin as el
import experiment as ex
import jax
import jax.numpy as jnp
import motors
import numpy as np
import params
from altitude import Diagnostics, Integral, altitude_measurement_noise
from altitude_control import feedback, throttle_for_force
from rpm_age import POLICIES, compensate
from rpm_feedback import measured_rpm
from rpm_transport import transport
from startup_control import braking
from strength_observer import update

Estimate = ty.Annotated[
    jax.Array,
    el.Component(
        "motor_strength_observer", el.ComponentType(el.PrimitiveType.F64, (5,))
    ),
]


Telemetry = ty.Annotated[
    jax.Array,
    el.Component("rpm_transport", el.ComponentType(el.PrimitiveType.F64, (33, 4))),
]


Prediction = ty.Annotated[
    jax.Array,
    el.Component("rpm_prediction", el.ComponentType(el.PrimitiveType.F64, (92, 4))),
]


@dataclass
class StrengthObserver(el.Archetype):
    rpm_prediction: Prediction = field(default_factory=lambda: jnp.zeros((92, 4)))
    rpm_transport: Telemetry = field(default_factory=lambda: jnp.zeros((33, 4)))
    motor_strength_observer: Estimate = field(
        default_factory=lambda: jnp.array([1.0, 0.0, 0.0, 0.0, 0.0])
    )


def controller(
    rpm_noise="exact",
    startup_braking=0.0,
    rpm_transport=None,
    rpm_age_policy="baseline",
):
    cfg = ex.configure()
    pwm, thrust, _, rpm = cfg.thrust_curve()
    k = float(np.linalg.lstsq(rpm[:, None] ** 2, thrust, rcond=None)[0][0])
    mass = cfg.mass
    horizon = POLICIES[rpm_age_policy]
    decay = (
        params.MOT_TIME_CONST / (cfg.fast_loop_time_step + params.MOT_TIME_CONST)
    ) ** 3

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
        telemetry: Telemetry,
        prediction: Prediction,
        commanded_pwm: motors.MotorPwm,
    ) -> tuple[
        motors.MotorInput, Integral, Diagnostics, Estimate, Telemetry, Prediction
    ]:
        noise = altitude_measurement_noise(seed, clock)
        height = pos.linear()[2] + noise[0]
        speed = vel.linear()[2] + noise[1]
        vertical = (pos.angular() @ jnp.array([0.0, 0.0, 1.0]))[2]
        observed_rpm = measured_rpm(motor_rpm, seed, clock, rpm_noise)
        if rpm_transport is not None:
            telemetry, observed_rpm = transport(
                telemetry, observed_rpm, seed, clock, rpm_transport
            )
        if horizon is not None:
            age = telemetry[32, 0] if rpm_transport is not None else 0.0
            prediction, observed_rpm = compensate(
                prediction,
                observed_rpm,
                age,
                clock,
                jnp.interp(commanded_pwm, pwm, rpm),
                decay,
                horizon,
            )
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
            telemetry,
            prediction,
        )

    return regulate
