"""Load the pinned upstream example without executing its main entrypoint."""

from pathlib import Path
import sys
import types

VENDOR = Path(__file__).resolve().parent / "vendor" / "drone"
sys.path.insert(0, str(VENDOR))


def corrected_motor_response():
    source_path = VENDOR / "sim.py"
    source = source_path.read_text(encoding="utf-8")
    old = "torque = rpm**2 * torque_constant * yaw_factor"
    new = "torque = rpm**2 * torque_constant * jnp.sign(yaw_factor)"
    if source.count(old) != 1:
        raise RuntimeError("Pinned motor model changed; refusing ambiguous patch")
    module = types.ModuleType("sim_corrected_torque")
    module.__file__ = str(source_path)
    sys.modules[module.__name__] = module
    exec(compile(source.replace(old, new), str(source_path), "exec"), module.__dict__)
    return module.motor_thrust_response


def fixed_mixer():
    source_path = VENDOR / "motors.py"
    source = source_path.read_text(encoding="utf-8")
    old = "jnp.positive(yaw * yaw_factor)"
    new = "yaw * yaw_factor > 0.0"
    if source.count(old) != 1:
        raise RuntimeError("Pinned mixer source changed; refusing an ambiguous patch")
    module = types.ModuleType("motors_fixed")
    module.__file__ = str(source_path)
    sys.modules[module.__name__] = module
    # Execute the same pinned example with exactly the one-line PR #1014 fix.
    exec(compile(source.replace(old, new), str(source_path), "exec"), module.__dict__)
    return module.motor_input_to_pwm
