"""Load the pinned upstream example without executing its main entrypoint."""

from pathlib import Path
import sys
import types

VENDOR = Path(__file__).resolve().parent / "vendor" / "drone"
sys.path.insert(0, str(VENDOR))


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
