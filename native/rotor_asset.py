"""Rig the four existing propellers in the pinned upstream EDU-450 GLB.

Geometry and materials are preserved; each entire disconnected propeller is
rigidly weighted to its hub bone. glTF is Y-up; body ENU maps (x,y,z) to (x,z,-y).
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def load(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"glTF"
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + size])
    return doc, bytearray(raw[28 + size :]), hashlib.sha256(raw).hexdigest()


def accessor(doc, binary, index):
    a = doc["accessors"][index]
    v = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]])
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    return np.ndarray(
        (a["count"], width),
        dtype,
        buffer=binary,
        offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(v.get("byteStride", width * dtype.itemsize), dtype.itemsize),
    ).copy()


def rig(source, destination):
    doc, binary, digest = load(source)
    original_bytes = bytes(binary)
    pivots, counts = {}, {}
    assigned = []
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            vertices = accessor(doc, binary, primitive["attributes"]["POSITION"])
            faces = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)
            _, inv = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
            f = inv[faces]
            edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            number, labels = connected_components(
                coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1]))),
                directed=False,
            )
            labels = labels[inv]
            weights = np.zeros((len(vertices), 4), dtype="<f4")
            weights[:, 0] = 1
            joints = np.zeros((len(vertices), 4), dtype="<u2")
            for label in range(number):
                mask = labels == label
                part = vertices[mask]
                low, high = part.min(0), part.max(0)
                # Whole disconnected blade+hub geometry, not a height cut.
                if low[1] > 0.04 and high[2] - low[2] > 0.24:
                    center = (low + high) / 2
                    motor = {
                        (True, True): 1,
                        (False, False): 2,
                        (True, False): 3,
                        (False, True): 4,
                    }[(center[0] > 0, center[2] > 0)]
                    assert motor not in pivots, "More than one candidate for a rotor"
                    pivots[motor] = center.tolist()
                    counts[motor] = int(mask.sum())
                    joints[mask, 0] = motor
            # No triangle can straddle a rotating/static boundary.
            assert np.all(joints[faces, 0] == joints[faces[:, :1], 0])
            assigned.append((primitive, joints, weights))
    assert set(pivots) == {1, 2, 3, 4}

    def append(array, kind, component):
        while len(binary) % 4:
            binary.append(0)
        view = len(doc["bufferViews"])
        data = np.ascontiguousarray(array).tobytes()
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        )
        binary.extend(data)
        index = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": view,
                "componentType": component,
                "count": len(array),
                "type": kind,
            }
        )
        return index

    root = len(doc["nodes"])
    for node in doc["nodes"]:
        if "mesh" in node:
            node["skin"] = 0
    doc["nodes"].append(
        {
            "name": "Root",
            "children": list(range(root)) + list(range(root + 1, root + 5)),
        }
    )
    for motor in range(1, 5):
        doc["nodes"].append({"name": f"Rotor_{motor}", "translation": pivots[motor]})
    inverse = np.tile(np.eye(4, dtype="<f4"), (5, 1, 1))
    for motor in range(1, 5):
        inverse[motor, :3, 3] = -np.array(pivots[motor])
    doc["skins"] = [
        {
            "name": "RotorRig",
            "skeleton": root,
            "joints": list(range(root, root + 5)),
            "inverseBindMatrices": append(
                inverse.transpose(0, 2, 1).reshape(5, 16), "MAT4", 5126
            ),
        }
    ]
    for primitive, joints, weights in assigned:
        primitive["attributes"]["JOINTS_0"] = append(joints, "VEC4", 5123)
        primitive["attributes"]["WEIGHTS_0"] = append(weights, "VEC4", 5126)
    doc["scenes"][doc.get("scene", 0)]["nodes"] = [root]
    # A bind-pose clip supplies standard glTF animation target paths. It does
    # not spin the rotors; their angles come exclusively from recorded RPM.
    times = append(np.array([[0], [1]], dtype="<f4"), "SCALAR", 5126)
    doc["accessors"][times].update(min=[0.0], max=[1.0])
    rotations = append(
        np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype="<f4"), "VEC4", 5126
    )
    doc["animations"] = [
        {
            "name": "BindPose",
            "samplers": [
                {"input": times, "output": rotations, "interpolation": "LINEAR"}
            ],
            "channels": [
                {"sampler": 0, "target": {"node": root + i, "path": "rotation"}}
                for i in range(1, 5)
            ],
        }
    ]
    assert bytes(binary[: len(original_bytes)]) == original_bytes
    doc["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary += b"\0" * (-len(binary) % 4)
    result = struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary))
    result += struct.pack("<I4s", len(encoded), b"JSON") + encoded
    result += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(result)
    metadata = {
        "source_sha256": digest,
        "rigged_sha256": hashlib.sha256(result).hexdigest(),
        "pivots_gltf": pivots,
        "rotor_vertex_counts": counts,
        "mesh_bytes_preserved": True,
        "body_spin_signs": [1, 1, -1, -1],
    }
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    print(json.dumps(rig(args.source, args.destination), indent=2))
