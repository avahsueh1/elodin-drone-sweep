# Source attribution

Unmodified reference files and measured motor data from
https://github.com/elodin-sys/elodin/tree/d76a3731086ff5cdf1d5b1aeb518f66177bb63e3/examples/drone
(Apache-2.0; license included). These Python files are reference material, not executed.

`model.py` adapts the rate PID, Quad-X mixer, inverse thrust polynomial,
RPM response, force/torque and drag equations into batched NumPy. EDU-450 constants
come from upstream `main.py`; motor geometry comes from `util.motor_positions`.
The quaternion integrator and simplified gyro measurements are local implementations.
