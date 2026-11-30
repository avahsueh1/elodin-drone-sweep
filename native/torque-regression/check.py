"""Require the regression to fail before and pass after the focused patch."""

from pathlib import Path
import os
import subprocess
import sys

source = Path(sys.argv[1]).resolve()
test = Path(__file__).with_name("test_motor_torque.py").resolve()
env = dict(
    os.environ, PYTHONPATH=str(source), JAX_PLATFORMS="cpu", JAX_ENABLE_X64="true"
)
cmd = [sys.executable, "-m", "pytest", str(test), "-q"]
before = subprocess.run(cmd, env=env, text=True, capture_output=True)
print(before.stdout, before.stderr, flush=True)
assert (
    before.returncode == 1
    and "2 failed" in before.stdout
    and "ACTUAL:" in before.stdout
), "Expected two numeric torque assertion failures"
p = source / "sim.py"
raw = p.read_text()
old = "torque = rpm**2 * torque_constant * yaw_factor"
assert raw.count(old) == 1
p.write_text(
    raw.replace(old, "torque = rpm**2 * torque_constant * jnp.sign(yaw_factor)")
)
after = subprocess.run(cmd, env=env, text=True, capture_output=True)
print(after.stdout, after.stderr, flush=True)
assert after.returncode == 0 and "2 passed" in after.stdout
print("CONFIRMED: original fails, sign-only torque passes", flush=True)
