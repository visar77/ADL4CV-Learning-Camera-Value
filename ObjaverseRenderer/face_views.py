"""Shared helpers for the six cube-face supplementary test views.

The supplementary views are stored beside, not inside, the eight cube-corner
test views, so the corpus test fingerprint and the existing scores stay valid:

    views/<object>/images/test_faces/000.png ... 005.png
    views/<object>/global_transforms/transforms_test_faces.json
    views/<object>/face_views.json        (render receipt, written last)

Only standard-library code lives here so Blender's bundled Python can import it.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from sampling import FACE_VIEW_LABELS, face_view_directions, test_view_directions


FACE_SPLIT = "test_faces"
FACE_MANIFEST = "global_transforms/transforms_test_faces.json"
FACE_RECEIPT = "face_views.json"
FACE_RECEIPT_VERSION = 1
# Scores carry this tag; bump it if the face scoring procedure changes.
FACE_SCORER = "face_views_v1"
PARITY_VIEW = 0
MIN_PARITY_PSNR = 35.0
# Stored test matrices are float32 values from Blender.
MATRIX_TOLERANCE = 1e-4


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normalize(vector):
    length = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(length) or length <= 0:
        raise ValueError(f"Cannot normalize {vector}")
    return [value / length for value in vector]


def look_at_matrix(center, distance, direction):
    """Camera-to-world matrix of a Blender camera at center + distance * direction.

    Off the poles this equals the corpus renderer's
    ``to_track_quat("-Z", "Y")`` orientation: the camera looks at the center
    and keeps world +Z up. At the poles (+z/-z faces) that is undefined, so
    image up is world +Y.
    """
    backward = _normalize(direction)
    up = [0.0, 0.0, 1.0] if abs(backward[2]) < 0.999 else [0.0, 1.0, 0.0]
    right = _normalize(_cross(up, backward))
    true_up = _cross(backward, right)
    location = [c + distance * d for c, d in zip(center, backward)]
    return [
        [right[0], true_up[0], backward[0], location[0]],
        [right[1], true_up[1], backward[1], location[1]],
        [right[2], true_up[2], backward[2], location[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matrix_difference(a, b):
    return max(abs(x - y) for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b))


def test_camera_frame(test_manifest):
    """Recover the orbit center and distance from the eight corner test cameras."""
    frames = test_manifest["frames"]
    expected = test_view_directions()
    if len(frames) != len(expected):
        raise ValueError(f"Expected {len(expected)} corner test cameras, found {len(frames)}")
    locations = [[row[3] for row in frame["transform_matrix"][:3]] for frame in frames]
    center = [sum(point[axis] for point in locations) / len(locations) for axis in range(3)]
    distances = [math.dist(point, center) for point in locations]
    distance = sum(distances) / len(distances)
    for index, (point, direction) in enumerate(zip(locations, expected)):
        offset = _sub(point, center)
        if abs(distances[index] - distance) > MATRIX_TOLERANCE * max(1.0, distance):
            raise ValueError(f"Test camera {index} is not on the common orbit")
        if math.dist([value / distance for value in offset], direction) > MATRIX_TOLERANCE * 10:
            raise ValueError(f"Test camera {index} is not at cube corner {direction}")
    return center, distance


def planned_cameras(test_manifest):
    """Return the parity matrix (a re-render of a stored corner) and the six face matrices."""
    center, distance = test_camera_frame(test_manifest)
    parity = look_at_matrix(center, distance, test_view_directions()[PARITY_VIEW])
    stored = test_manifest["frames"][PARITY_VIEW]["transform_matrix"]
    difference = matrix_difference(parity, stored)
    if difference > MATRIX_TOLERANCE * max(1.0, distance):
        raise ValueError(f"Look-at matrix differs from stored corner camera by {difference:.3g}")
    faces = [look_at_matrix(center, distance, direction) for direction in face_view_directions()]
    return {"center": center, "distance": distance, "parity": parity, "faces": faces}


def face_manifest(camera_angle_x, matrices):
    frames = []
    for index, (label, matrix) in enumerate(zip(FACE_VIEW_LABELS, matrices, strict=True)):
        frames.append({
            "file_path": f"images/{FACE_SPLIT}/{index:03d}",
            "transform_matrix": matrix,
            "direction": label,
        })
    return {"camera_angle_x": camera_angle_x, "frames": frames}


COMBINED_FIELD = "metrics_14view"


def combined_scores(corner, face):
    """Average the eight corner and six face per-view scores of one reconstruction.

    Returns None unless both score sets are complete. Averages are plain means
    over all fourteen per-view values, like the eight-view averages.
    """
    views = []
    for scores in (corner, face):
        per_view = scores.get("per_view") if isinstance(scores, dict) else None
        if not per_view:
            return None
        views.extend(per_view.values())
    averages = {}
    for metric in ("PSNR", "SSIM"):
        values = [view.get(metric) for view in views]
        if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
            return None
        averages[metric] = sum(values) / len(values)
    return {"averages": averages, "view_counts": {
        "corner": len(corner["per_view"]), "face": len(face["per_view"]),
    }}


def update_combined(result):
    """Recompute every 14-view average from the stored corner and face scores."""
    corner, face = result.get("metrics", {}), result.get("face_metrics", {})
    combined = {}
    for name in face:
        scores = combined_scores(corner.get(name), face[name])
        if scores is not None:
            combined[name] = scores
    if combined:
        result[COMBINED_FIELD] = combined
    else:
        result.pop(COMBINED_FIELD, None)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def face_fingerprint(object_dir):
    """Identify the face cameras and image bytes, like evaluate_metrics.evaluation_fingerprint."""
    object_dir = Path(object_dir)
    manifest = json.loads((object_dir / FACE_MANIFEST).read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for frame in manifest["frames"]:
        digest.update(file_sha256(object_dir / f"{frame['file_path']}.png").encode())
    return digest.hexdigest()


def read_receipt(object_dir):
    path = Path(object_dir) / FACE_RECEIPT
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def faces_complete(object_dir):
    object_dir = Path(object_dir)
    receipt = read_receipt(object_dir)
    if not receipt or receipt.get("status") != "complete" or not (object_dir / FACE_MANIFEST).is_file():
        return False
    return all((object_dir / "images" / FACE_SPLIT / f"{index:03d}.png").is_file()
               for index in range(len(FACE_VIEW_LABELS)))


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as pending:
        temporary = Path(pending.name)
        try:
            json.dump(value, pending, indent=2)
            pending.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
