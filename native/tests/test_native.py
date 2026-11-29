import experiment as ex
import numpy as np


def test_seed_zero_gyro_matches_upstream():
    args = list(ex.trial_inputs(np.array([1.0]), np.array([1.0]), np.array([0]), 123))
    args[1] = np.array([0], dtype=np.uint64)
    seeded = ex.make_runner(ex.build("before", "pitch"), 120)(*args)
    # The unmodified gyro doesn't read TrialSeed, so Elodin omits that component.
    upstream = ex.make_runner(
        ex.build("before", "pitch", upstream_gyro=True), 120, seed_component=False
    )(*args)
    for a, b in zip(seeded, upstream):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


def test_repeatable_and_distinct_seeds():
    args = list(ex.trial_inputs(np.ones(2), np.ones(2), np.array([0, 0]), 123))
    args[1] = np.array([11, 12], dtype=np.uint64)
    run = ex.make_runner(ex.build("after", "yaw_stress"), 360)
    first = run(*args)
    second = run(*args)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(np.asarray(first[3])[0], np.asarray(first[3])[1], atol=1e-8)


def test_zero_thrust_falls_under_gravity():
    args = (
        np.array([[1.0, 0.0, 0.4]]),
        np.array([0], dtype=np.uint64),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([10.0]),
    )
    _, env, pos, vel = ex.make_runner(ex.build("before", "pitch"), 15)(*args)
    np.testing.assert_allclose(
        np.asarray(pos)[0, -1], 10 - 0.5 * 9.81 * 0.05**2, atol=0.0004
    )
    assert np.asarray(vel)[0, -1] < -0.48
    assert np.asarray(env)[0, 2] == 0


def test_physics_substeps_converge_at_nominal_setting():
    args = ex.trial_inputs(np.ones(1), np.ones(1), np.array([0]), 123)
    # Changing sensor sample rate changes a white-noise realization. Isolate
    # numerical timestep effects by disabling measurement noise in this check.
    a = ex.make_runner(ex.build("after", "pitch", 3, sensor_noise=False), 600)(*args)
    b = ex.make_runner(ex.build("after", "pitch", 6, sensor_noise=False), 600)(*args)
    np.testing.assert_allclose(np.asarray(a[2]), np.asarray(b[2]), atol=0.03)
    np.testing.assert_allclose(np.asarray(a[3]), np.asarray(b[3]), atol=0.05)
