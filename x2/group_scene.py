import os, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "snapdragon-x2-iris-360/x2")
)
from projections import attach
import scene
from orb import Orb

profile = sys.argv.pop(1)
devices = []
load = Orb.load


def install(net):
    load(net)
    passes = int(os.environ.get("X2_REFINE", 0))
    if passes and not getattr(net, "_refining", False):
        from sparse_cpu import enable

        enable(net, passes)
        net._refining = True
        print("Sparse depth refinement passes", passes)
    if not devices and profile != "cpu":
        devices.extend(attach(net, profile))


Orb.load = install
forward = Orb.forward


def capture(net, *args, **kwargs):
    global depth
    result = forward(net, *args, **kwargs)
    depth = dict(distance=result.distance, valid=result.mask & ~result.sky_mask)
    return result


Orb.forward = capture
export = scene.export


def save(s, path):
    export(s, path)
    torch.save(depth, path / "depth.pt")


scene.export = save
try:
    scene.main()
finally:
    for d in devices:
        d.close()
