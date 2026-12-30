import argparse, time, resource
from pathlib import Path
import torch, orb
from PIL import Image
from mundus.fast import FastSplats
from mundus.types.geometry import Geometry
from orb.stages.split.rig import icosphere_rig
from export import export
from preview import preview

base = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "image",
        type=Path,
        nargs="?",
        default=base / "moge/example_images/panorama/Braunschweig_Panoram.jpg",
    )
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--tokens", type=int, default=576)
    p.add_argument("--budget", type=int, default=250000)
    p.add_argument("--out", type=Path, default=Path("demo"))
    p.add_argument("--views", type=int, choices=[12, 42], default=42)
    args = p.parse_args()
    if args.width % 32 or not 512 <= args.width <= 2048:
        p.error("Width must be 512 to 2048, divisible by 32")
    if not 256 <= args.tokens <= 3600:
        p.error("Use 256 to 3600 tokens")
    build = FastSplats(args.budget)
    start = time.monotonic()
    im = Image.open(args.image).convert("RGB")
    print(im.size, torch.__version__, torch.get_num_threads())
    if im.width != 2 * im.height:
        p.error("Expected a 2:1 equirectangular panorama")
    im = im.resize((args.width, args.width // 2), Image.Resampling.LANCZOS)
    net = orb.Orb(weights=base / "model.pt")
    net.split.rig = icosphere_rig(args.views)
    net.depth.refine_steps = 0
    net.depth.batch_size = 1
    net.load()
    net.depth.model.num_tokens_range = [args.tokens, args.tokens]
    for stage in net.children():
        stage.register_forward_hook(
            lambda m, i, o: print(type(m).__name__, round(time.monotonic() - start, 2))
        )
    import numpy as np

    result = net(torch.from_numpy(np.array(im)).float() / 255)
    print(result.meta)
    g = Geometry.from_orb(result)
    print("valid", g.valid.float().mean().item())
    s = build(g)
    args.out.mkdir(parents=True, exist_ok=True)
    export(s, args.out)
    print(
        "seconds",
        time.monotonic() - start,
        "peak KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    preview(args.out)


if __name__ == "__main__":
    main()
