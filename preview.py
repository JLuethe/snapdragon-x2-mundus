"""Build a portable point preview from our binary PLY layout."""

import base64
import sys
from pathlib import Path
import numpy as np


def preview(folder):
    with (folder / "world.ply").open("rb") as f:
        assert f.readline() == b"ply\n"
        assert f.readline() == b"format binary_little_endian 1.0\n"
        n = int(f.readline().split()[-1])
        for _ in range(17):
            assert f.readline().startswith(b"property float ")
        assert f.readline() == b"end_header\n"
        rows = np.fromfile(f, dtype="<f4").reshape(n, 17)
    assert np.isfinite(rows).all()
    points = np.empty((n, 4), dtype="<f4")
    points[:, :3] = rows[:, :3]
    colors = points.view("u1")[:, 12:]
    colors[:, :3] = np.clip(127.5 + 71.93417 * rows[:, 6:9], 0, 255).round()
    colors[:, 3] = 255
    template = Path(__file__).with_name("viewer.html").read_text()
    staged = folder / "preview.part"
    staged.write_text(
        template.replace("DATA_HERE", base64.b64encode(points).decode()).replace(
            "COUNT_HERE", f"{n:,}"
        )
    )

    staged.replace(folder / "preview.html")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        preview(Path(name))
