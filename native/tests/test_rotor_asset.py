import os
from pathlib import Path

import numpy as np
import pytest
from rotor_asset import accessor, load


def test_rig_bind_pose_and_all_four_rigid_propellers():
    path = (
        Path(os.environ.get("ELODIN_ASSETS", ".tools/editor/assets"))
        / "edu-450-rotors.glb"
    )
    if not path.exists():
        pytest.skip("Generated rotor asset not present")
    doc, binary, _ = load(path)
    skin = doc["skins"][0]
    inverse = (
        accessor(doc, binary, skin["inverseBindMatrices"])
        .reshape(5, 4, 4)
        .transpose(0, 2, 1)
    )
    transforms = np.tile(np.eye(4), (5, 1, 1))
    for i in range(1, 5):
        transforms[i, :3, 3] = doc["nodes"][skin["joints"][i]]["translation"]
    np.testing.assert_allclose(
        transforms @ inverse, np.tile(np.eye(4), (5, 1, 1)), atol=1e-7
    )
    counts = np.zeros(5, dtype=int)
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            joints = accessor(doc, binary, p["attributes"]["JOINTS_0"])
            weights = accessor(doc, binary, p["attributes"]["WEIGHTS_0"])
            np.testing.assert_array_equal(weights[:, 0], np.ones(len(weights)))
            np.testing.assert_array_equal(weights[:, 1:], np.zeros((len(weights), 3)))
            counts += np.bincount(joints[:, 0], minlength=5)
    assert np.all(counts[1:] > 1000) and counts[0] > sum(counts[1:])
    np.testing.assert_array_equal(
        np.sign(transforms[1:, [0, 2], 3]), [[1, 1], [-1, -1], [1, -1], [-1, 1]]
    )
