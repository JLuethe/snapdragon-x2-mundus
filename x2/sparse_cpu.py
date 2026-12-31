"""CPU implementation of the three sparse operations used in the MoGe-3 refiner."""

from types import SimpleNamespace, ModuleType
import itertools, sys
import numpy as np
import torch
from torch import nn


def index(c, shape):
    b, y, x, z = c.T
    return ((b * shape[1] + y) * shape[2] + x) * shape[3] + z


def neighborhood(coords, shape):
    points = coords.numpy().astype(np.int64)
    ids = index(points, shape)
    order = np.argsort(ids)
    table = ids[order]
    links = []
    for offset in itertools.product((-1, 0, 1), repeat=3):
        target = points + np.array([0, *offset])
        key = index(target, shape)
        pos = table.searchsorted(key).clip(0, len(ids) - 1)
        dest = np.flatnonzero(
            (table[pos] == key)
            & (target >= 0).all(1)
            & (target < np.array(shape[:-1])).all(1)
        )
        links.append((torch.from_numpy(dest), torch.from_numpy(order[pos[dest]])))
    return links


class SubmanifoldConv3d(nn.Module):
    def __init__(self, ci, co, kernel_size, algorithm=None):
        super().__init__()
        assert kernel_size == 3
        self.weight = nn.Parameter(torch.empty(co, 3, 3, 3, ci))
        self.bias = nn.Parameter(torch.empty(co))

    def forward(self, x, coords, shape, neighbor_cache=None):
        if neighbor_cache is None:
            neighbor_cache = neighborhood(coords, shape)
        y = self.bias.expand(len(x), -1).clone()
        for w, (dst, src) in zip(
            self.weight.flatten(1, 3).unbind(1), neighbor_cache, strict=True
        ):
            if len(dst):
                y.index_add_(
                    0,
                    dst,
                    torch.nn.functional.linear(x.index_select(0, src), w.contiguous()),
                )
        return y, neighbor_cache


class SparsePool3d(nn.Module):
    def __init__(self, kernel_size, stride, reduce):
        super().__init__()
        assert stride == kernel_size and reduce == "mean"
        self.factor = stride

    def forward(self, x, coords, shape, output_shape):
        c = coords.clone()
        c[:, 1:] //= self.factor
        _, rows, inv = np.unique(
            index(c.numpy().astype(np.int64), output_shape),
            return_index=True,
            return_inverse=True,
        )
        inv = torch.from_numpy(inv.reshape(-1))
        z = x.new_zeros(len(rows), x.shape[1])
        z.index_add_(0, inv, x)
        z /= torch.bincount(inv)[:, None]
        return z, c[rows], output_shape, SimpleNamespace(T=inv)


class SparseUpsample3d(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        assert mode == "nearest"

    def forward(
        self, feats, coords, shape, output_coords, output_shape, neighbor_cache
    ):
        return feats.index_select(0, neighbor_cache), output_coords, output_shape, None


def enable(net, steps):
    # Only fill the import surface used by the pinned MoGe sparse blocks.
    pkg = ModuleType("flex_gemm")
    pkg.nn = ModuleType("flex_gemm.nn")
    pkg.ops = ModuleType("flex_gemm.ops")
    pkg.ops.NeighborCache = object
    for layer in (SubmanifoldConv3d, SparsePool3d, SparseUpsample3d):
        setattr(pkg.nn, layer.__name__, layer)
    from unittest.mock import patch

    with patch.dict(
        sys.modules,
        {"flex_gemm": pkg, "flex_gemm.nn": pkg.nn, "flex_gemm.ops": pkg.ops},
    ):
        from moge.model.modules.sparse_unet import Sparse3DUNet
    state = torch.load(
        net.depth.checkpoint, weights_only=True, mmap=True, map_location="cpu"
    )
    config = state["model_config"]
    with torch.device("meta"):
        refiner = Sparse3DUNet(**config["refiner"])
    refiner.load_state_dict(
        {
            k[len("refiner.") :]: v
            for k, v in state["model"].items()
            if k.startswith("refiner.")
        },
        strict=True,
        assign=True,
    )
    net.depth.model.refiner = refiner.eval()
    net.depth.model.refiner_depth_resolution = config.get(
        "refiner_depth_resolution", 256
    )
    net.depth.refine_steps = steps
