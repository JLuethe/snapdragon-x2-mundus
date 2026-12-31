"""Use Dev navigation on a fixed, normalized copy of the Fast scene."""

import sys
from types import ModuleType
from unittest.mock import patch
import torch
from mundus.dev.nav import planner
from mundus.dev.render.cubemap import CubemapRenderer


class CpuRenderer(CubemapRenderer):
    def __init__(self, splats, frame):
        from walk import world

        super().__init__(splats, frame)
        self.scene = world(splats, 0)
        if len(self.scene.means) != len(splats["means"]):
            raise ValueError("Planner requires original splat indices")

    def _rasterize(
        self,
        c2w,
        intrinsics,
        width,
        height,
        *,
        override_color=None,
        render_mode="RGB+ED",
    ):
        from walk import project

        colors, alphas, medians, indices = [], [], [], []
        for i, (cam, k) in enumerate(zip(c2w, intrinsics, strict=True)):
            features = override_color
            if features is not None and features.ndim == 3:
                features = features[i]
            px, med, ids, blend = project(
                self.scene, cam, k, width, height, features, True
            )
            colors.append(
                blend
                if features is not None
                else px[..., : 4 if render_mode == "RGB+ED" else 3]
            )
            alphas.append(px[..., 4:])
            medians.append(med)
            indices.append(ids)
        return (
            torch.stack(colors),
            torch.stack(alphas),
            (torch.stack(medians), torch.stack(indices)),
        )

    def render_bundles(self, *args, **kwargs):
        # The parent's local import obtains the two tensors already computed above.
        api = ModuleType("fornax.rendering")
        api.median_depth = lambda meta: meta
        with patch.dict(sys.modules, {"fornax.rendering": api}):
            return super().render_bundles(*args, **kwargs)


def probe_cpu(step, limit):
    # The upstream batch loop expects the probe to consume the first camera.
    step(0, 1)
    return 1


@patch("mundus.dev.render.batching._probe_batch_size", probe_cpu)
@patch.object(planner, "LIMIT_RENDER_RES", 256)
def plan(splats, path, moves):
    data = torch.load(path, map_location="cpu", weights_only=True)
    radial = data["distance"]
    valid = data["valid"] & torch.isfinite(radial) & (radial > 0)
    if not valid.any():
        raise ValueError("No usable depth")
    unit = radial[valid].median()
    normalized = torch.nn.ParameterDict(dict(splats.items()))
    normalized["means"] = torch.nn.Parameter(
        splats["means"] / unit, requires_grad=False
    )
    normalized["scales"] = torch.nn.Parameter(
        splats["scales"] - unit.log(), requires_grad=False
    )
    with patch.object(planner, "CubemapRenderer", CpuRenderer):
        route = planner.Planner.create(radial / unit, normalized)
    print("Planner free range", route.free, "unit", float(unit))
    stops = []
    for remaining in reversed(range(1, moves + 1)):
        decision = route.decide(lambda: None, remaining)
        if decision is None:
            break
        direction, tz = decision["direction"], decision["tz"]
        origin = route.anchor(decision) or [0, 0, 0]
        pos = (
            torch.tensor(origin) + torch.tensor(route.frame.translation(direction, tz))
        ) * unit
        print("Waypoint", direction, pos.tolist())
        stops.append(pos.tolist())
        route.apply(decision)
    return stops
