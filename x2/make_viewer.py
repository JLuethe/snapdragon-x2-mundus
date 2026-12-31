"""Package our degree-zero PLY for an offline, instanced Gaussian renderer."""

import base64
import json
import sys
from pathlib import Path

import numpy as np


def package(folder, source=None):
    with open(folder / "world.ply", "rb") as f:
        assert f.readline() == b"ply\n"
        assert f.readline() == b"format binary_little_endian 1.0\n"
        count = int(f.readline().split()[-1])
        for _ in range(17):
            assert f.readline().startswith(b"property float ")
        assert f.readline() == b"end_header\n"
        a = np.fromfile(f, dtype="<f4").reshape(count, 17)
    # Four RGBA texels per instance. Precompute covariance axes in scene coordinates.
    packed = np.zeros((count, 4, 4), dtype="<f4")
    packed[:, 0, :3] = a[:, :3]
    packed[:, 0, 3] = 1 / (1 + np.exp(-a[:, 9]))
    w, x, y, z = a[:, 13:17].T
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 1, 0)
    packed[:, 1:, :3] = R * np.exp(a[:, 10:13, None])
    packed[:, 1:, 3] = np.clip(0.5 + 0.28209479177 * a[:, 6:9], 0, 1)
    assert np.isfinite(packed).all()
    near = np.percentile(np.linalg.norm(a[:, :3], axis=1), 2)
    html = Path(__file__).with_name("gaussian.html").read_text()
    request = folder.parent / "request.json"
    if source is None and request.exists():
        source = Path(
            json.loads(request.read_text())["image"] or folder.parent / "panorama.png"
        )
    texture = ""
    if source and source.is_file():
        import io

        from PIL import Image

        with Image.open(source) as im:
            if im.width != im.height * 2:
                raise ValueError("Expected a 2:1 texture")
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            texture = "data:image/png;base64," + base64.b64encode(
                buf.getvalue()
            ).decode("ascii")
    info = folder / "surfaces.json"
    visible = count
    if info.exists():
        surface = json.loads(info.read_text())
        visible = surface["visible"]
        if visible + surface["backing"] != count:
            raise ValueError("Mismatched backing counts")
    elif folder.name == "walk" and request.exists():
        visible = min(count, json.loads(request.read_text())["budget"])
    html = html.replace("VISIBLE_COUNT", str(int(visible))).replace(
        "PANORAMA_URL", texture
    )
    path = folder / "waypoints.json"
    stops = json.loads(path.read_text()) if path.exists() else []
    if stops:
        stops = np.array(stops, dtype=float)
        if stops.ndim != 2 or stops.shape[1] != 3:
            raise ValueError("Expected 3D waypoints")
        stops = stops.tolist()
    html = html.replace("WAYPOINTS", json.dumps(stops, allow_nan=False))
    html = html.replace("SPLAT_COUNT", str(count)).replace(
        "NEAR_RANGE", str(float(near))
    )
    temp = folder / "explore.part"
    temp.write_text(
        html.replace("SPLAT_DATA", base64.b64encode(packed).decode("ascii"))
    )

    temp.replace(folder / "explore.html")


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
