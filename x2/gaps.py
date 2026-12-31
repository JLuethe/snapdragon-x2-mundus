"""Complete small occlusion gaps from a translated face using observed background."""

import math

import torch
from mundus.dev.mask.fill import fill_hole_mask


def candidates(rgb, depth, alpha, pose, k, original, limit=1024):
    # Only bridge a hole when opposite sides support the same depth.
    mask = torch.from_numpy(fill_hole_mask(alpha.numpy()).copy())
    y, x = torch.where(mask)
    if not len(x):
        return None
    if len(x) > limit:
        keep = torch.linspace(0, len(x) - 1, limit).long()
        x, y = x[keep], y[keep]
    h, w = depth.shape
    best = torch.zeros(len(x))
    colour = torch.zeros(len(x), 3)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for step in (1, 2, 4, 8):
            a, b = (y - dy * step, x - dx * step), (y + dy * step, x + dx * step)
            if dy:
                bounds = (y >= step) & (y < h - step)
            else:
                bounds = torch.ones_like(y, dtype=torch.bool)
            if dx:
                bounds &= (x >= step) & (x < w - step)
            ids = torch.where(bounds)[0]
            a, b = (a[0][ids], a[1][ids]), (b[0][ids], b[1][ids])
            z1, z2 = depth[a], depth[b]
            z = (z1 + z2) * 0.5
            good = (
                (alpha[a] > 0.9)
                & (alpha[b] > 0.9)
                & ((z1 - z2).abs() < 0.06 * z)
                & (z > best[ids])
            )
            if not good.any():
                continue
            colors = (
                rgb[a] / alpha[a][:, None].clamp_min(0.01)
                + rgb[b] / alpha[b][:, None].clamp_min(0.01)
            ) * 0.5
            best[ids[good]] = z[good]
            colour[ids[good]] = colors[good]
    good = (best > 0) & torch.isfinite(best)
    if not good.any():
        return None
    z = best[good]
    local = (
        torch.stack(
            [
                (x[good] + 0.5 - k[0, 2]) / k[0, 0],
                (y[good] + 0.5 - k[1, 2]) / k[1, 1],
                torch.ones_like(z),
            ],
            1,
        )
        * z[:, None]
    )
    xyz = local @ pose[:3, :3].T + pose[:3, 3]
    radius = xyz.norm(dim=1)
    # Reject anything that might overwrite a surface seen by the source camera.
    dist = original["distance"]
    rows, cols = dist.shape
    u = ((0.5 + torch.atan2(xyz[:, 0], xyz[:, 2]) / math.tau) * cols).long() % cols
    v = (
        ((-xyz[:, 1] / radius.clamp_min(1e-6)).clamp(-1, 1).acos() * rows / math.pi)
        .long()
        .clamp(0, rows - 1)
    )
    size = 0.78 * z / k[0, 0]
    behind = original["valid"][v, u].bool() & (radius > dist[v, u] + 3 * size)
    if not behind.any():
        return None
    return xyz[behind], colour[good][behind].clamp(0, 1), size[behind]


def append_backing(scene, parts):
    if not parts:
        return scene, 0
    xyz, rgb, sizes = (torch.cat(p) for p in zip(*parts, strict=True))
    n = len(xyz)
    extra = dict(
        means=xyz,
        sh0=((rgb - 0.5) / 0.28209479177387814)[:, None, :],
        scales=sizes.log()[:, None].expand(n, 3),
        quats=xyz.new_tensor([1, 0, 0, 0]).expand(n, 4),
    )
    out = torch.nn.ParameterDict()
    for key, value in scene.items():
        if key == "opacities":
            extension = value.new_full((n, *value.shape[1:]), math.log(3))
        elif key == "shN":
            extension = value.new_zeros((n, *value.shape[1:]))
        else:
            extension = extra[key].to(value.dtype)
        out[key] = torch.nn.Parameter(
            torch.cat([value.detach(), extension]), requires_grad=False
        )
    return out, n
