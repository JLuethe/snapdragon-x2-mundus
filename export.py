import numpy as np


def export(s, folder):
    xyz = s["means"].numpy()
    rows = np.column_stack(
        (
            xyz,
            np.zeros_like(xyz),
            s["sh0"][:, 0].numpy(),
            s["opacities"].numpy(),
            s["scales"].numpy(),
            s["quats"].numpy(),
        )
    ).astype("<f4")
    if not np.isfinite(rows).all() or not np.allclose(
        np.linalg.norm(rows[:, -4:], axis=1), 1, atol=1e-4
    ):
        raise ValueError("Invalid splats")
    fields = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    with (folder / "world.ply").open("wb") as f:
        f.write(
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n".encode()
        )
        for name in fields.split():
            f.write(f"property float {name}\n".encode())
        f.write(b"end_header\n")
        rows.tofile(f)
    print(
        len(rows),
        "splats, radial percentiles",
        np.percentile(np.linalg.norm(xyz, axis=1), [5, 50, 95]),
    )
