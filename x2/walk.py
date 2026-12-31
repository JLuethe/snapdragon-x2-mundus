"""Apply the upstream Mundus Dev disocclusion shell on a native CPU rasterizer."""

import ctypes as C
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export import export
from mundus.dev.train import shell
from mundus.dev.train.sweep import World, opacity_mask
from PIL import Image
from preview import preview

raster = C.CDLL("./raster.so").raster
raster.argtypes = (
    [C.c_int] + [C.c_void_p] * 7 + [C.c_int, C.c_int] + [C.c_void_p] * 5 + [C.c_int]
)
raster.restype = None


def world(s, minimum):
    if s["shN"].numel():
        raise ValueError("Expected degree zero")
    keep = opacity_mask(s, minimum)
    q = s["quats"][keep]
    return World(
        s["means"][keep],
        q / q.norm(dim=-1, keepdim=True),
        s["scales"][keep].exp(),
        s["opacities"][keep].sigmoid(),
        s["sh0"][keep],
        s["sh0"][keep],
        0,
    )


def project(w, pose, K, width, height, features=None, aux=False):
    px = torch.zeros(height, width, 5, dtype=torch.float32)
    med = torch.zeros(height, width, dtype=torch.float32) if aux else None
    ids = torch.full((height, width), -1, dtype=torch.int32) if aux else None
    channels = 0
    blend = None
    if features is not None:
        features = features.cpu().float().contiguous()
        if features.ndim != 2 or features.shape[0] != len(w.means):
            raise ValueError("Bad features")
        channels = features.shape[1]
        blend = torch.zeros(height, width, channels, dtype=torch.float32)
    arrays = [
        a.float().cpu().contiguous()
        for a in (w.means, w.quats, w.scales, w.opacities, w.sh0, pose, K)
    ]
    if [t.numel() for t in arrays] != [len(w.means) * i for i in (3, 4, 3, 1, 3)] + [
        16,
        9,
    ]:
        raise ValueError("Tensor shape")
    raster(
        len(w.means),
        *[a.data_ptr() for a in arrays],
        width,
        height,
        *(
            a.data_ptr() if a is not None else None
            for a in (px, med, ids, features, blend)
        ),
        channels,
    )
    return px, med, ids, blend


def render(w, pose, K):
    px, *_ = project(w, pose, K, shell.FACE_RES, shell.FACE_RES)
    return px[:, :, :3], px[:, :, 3], px[:, :, 4]


def read(path):
    with path.open("rb") as f:
        assert f.readline() == b"ply\n"
        assert f.readline() == b"format binary_little_endian 1.0\n"
        n = int(f.readline().split()[-1])
        for _ in range(17):
            assert f.readline().startswith(b"property float ")
        assert f.readline() == b"end_header\n"
        a = torch.from_numpy(np.fromfile(f, dtype="<f4").reshape(n, 17))
    return torch.nn.ParameterDict(
        {
            k: torch.nn.Parameter(v.contiguous(), requires_grad=False)
            for k, v in dict(
                means=a[:, :3],
                quats=a[:, 13:],
                scales=a[:, 10:13],
                opacities=a[:, 9],
                sh0=a[:, None, 6:9],
                shN=a.new_empty(n, 0, 3),
            ).items()
        }
    )


def setup():
    detailed = os.environ.get("X2_DETAIL") == "1"
    shell.FACE_RES = 384 if detailed else 192
    shell.CELL_BUDGET = 3200000 if detailed else 800000
    shell.World = SimpleNamespace(of=world)
    shell._render = render


@torch.inference_mode()
def main(path, out):
    setup()
    start = time.monotonic()
    s = read(path)
    before = world(s, 0)
    distance = float(before.means.norm(dim=-1).quantile(0.05))
    views = []
    for x, z in [(0, 0), (0.18, 0), (-0.18, 0), (0, 0.23)]:
        m = np.eye(4)
        m[:3, 3] = np.array([x, 0, z]) * distance
        views.append(SimpleNamespace(c2w=m))
    moves = int(os.environ.get("X2_MOVES", 0))
    stops = []
    if moves:
        from navigation import plan

        stops = plan(s, path.with_name("depth.pt"), moves)
        for pos in stops:
            m = np.eye(4)
            m[:3, 3] = pos
            views.append(SimpleNamespace(c2w=m))
    path_detail = os.environ.get("X2_PATH_DETAIL") == "1"
    if path_detail:
        # The endpoints alone miss occlusions opened halfway through a move.
        # Keep these helper cameras out of the viewer's waypoint list.
        for stop in stops:
            m = np.eye(4)
            m[:3, 3] = np.asarray(stop) * 0.5
            views.append(SimpleNamespace(c2w=m))
        shell.CELL_BUDGET = 4800000
    print("Rendering", 6 * len(views), "views, near range", distance)
    filled, extra = shell.disocclusion_shell(s, views)
    print("Added", extra, "in", time.monotonic() - start)
    if extra == 0:
        raise ValueError("no hidden backing generated")
    out.mkdir(parents=True, exist_ok=True)
    (out / "waypoints.json").write_text(json.dumps(stops, allow_nan=False))
    after = world(filled, 0)
    if os.environ.get("X2_DETAIL") == "1":
        from mundus.dev.train.sweep_path import cube_poses

        shell.FACE_RES = 256
        poses = [
            pose
            for point in (stops or [[distance * 0.5, 0.0, 0.0]])
            for pose in cube_poses(torch.tensor(point, dtype=torch.float32))
        ]
        h = shell.FACE_RES / 2
        K = torch.tensor([[h, 0, h], [0, h, h], [0, 0, 1]])

        def coverage(scene):
            return torch.stack([render(scene, pose, K)[2] for pose in poses])

        a0 = coverage(before)
        repaired = 0
        if path_detail and stops:
            from gaps import append_backing, candidates

            original = torch.load(
                path.with_name("depth.pt"), map_location="cpu", weights_only=True
            )
            parts = []
            alpha = []
            for pose in poses:
                rgb, z, a = render(after, pose, K)
                alpha.append(a)
                part = candidates(rgb, z, a, pose, K, original)
                if part is not None:
                    parts.append(part)
            a1 = torch.stack(alpha)
            proposal, count = append_backing(filled, parts)
            if count:
                candidate = world(proposal, 0)
                a2 = coverage(candidate)
                if (a2 < 0.5).sum() < (a1 < 0.5).sum() and not (
                    (a1 >= 0.5) & (a2 < 0.5)
                ).any():
                    after, filled, repaired, a1 = candidate, proposal, count, a2
                    extra += count
                del candidate, proposal
        else:
            a1 = coverage(after)

        def stats(a, b):
            return dict(
                pixels=a.numel(),
                before=int((a < 0.5).sum()),
                after=int((b < 0.5).sum()),
                new_holes=int(((a >= 0.5) & (b < 0.5)).sum()),
            )

        report = dict(
            face_resolution=256,
            repaired_splats=repaired,
            backing_cell_budget=shell.CELL_BUDGET,
            shell_positions=len(views),
            destinations=stats(a0, a1),
        )
        if path_detail and stops:
            # Test at positions that the shell builder never saw.
            samples = [
                pose for stop in stops for pose in cube_poses(torch.tensor(stop) * 0.75)
            ]

            def holes(scene):
                return torch.stack([render(scene, pose, K)[2] for pose in samples])

            report["held_out"] = stats(holes(before), holes(after))
        (out / "coverage.json").write_text(json.dumps(report, indent=2))

        print(
            "Translated views",
            len(poses),
            "pixels below half opacity before and after",
            int((a0 < 0.5).sum()),
            int((a1 < 0.5).sum()),
            "of",
            a0.numel(),
        )
    (out / "surfaces.json").write_text(
        json.dumps(dict(visible=len(s["means"]), backing=extra))
    )
    export(filled, out)
    shell.FACE_RES = 384
    h = shell.FACE_RES / 2
    K = torch.tensor([[h, 0, h], [0, h, h], [0, 0, 1]])
    for shift in [0, 0.13, 0.27]:
        pose = torch.eye(4)
        pose[0, 3] = distance * shift
        for name, w in [("before", before), ("after", after)]:
            rgb, depth, a = render(w, pose, K)
            print(name, shift, "low coverage %", float((a < 0.5).float().mean() * 100))
            Image.fromarray((rgb.clamp(0, 1) * 255).byte().numpy()).save(
                out / f"{name}-{shift}.png"
            )

    preview(out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
