import torch, orb
import sparse_cpu as sc
from PIL import Image
import time


@torch.inference_mode()
def test():
    torch.manual_seed(7)
    layer = sc.SubmanifoldConv3d(3, 4, 3)
    layer.weight.normal_()
    layer.bias.normal_()
    mask = torch.rand(1, 4, 4, 4) > 0.4
    x = torch.randn(*mask.shape, 3) * mask.unsqueeze(-1)
    r, _ = layer(x[mask], torch.nonzero(mask).int(), x.shape)
    expected = torch.nn.functional.conv3d(
        x.permute(0, 4, 1, 2, 3),
        layer.weight.permute(0, 4, 1, 2, 3),
        layer.bias,
        padding=1,
    ).permute(0, 2, 3, 4, 1)[mask]
    torch.testing.assert_close(r, expected, atol=1e-5, rtol=1e-5)
    print("sparse vs dense max delta", float((r - expected).abs().max()))
    net = orb.Orb(weights="../model.pt")
    net.load()
    sc.enable(net, 3)
    model = net.depth.model
    im = Image.open("../moge/example_images/panorama/Braunschweig_Panoram.jpg").resize(
        (640, 320)
    )
    crop = net.split(orb.Panorama.parse(im, "cpu")).images[:1]
    t = time.monotonic()
    y = model.infer(
        crop,
        fov_x=torch.tensor([90.0]),
        apply_mask=False,
        num_tokens=256,
        refine_steps=3,
    )
    print(
        "depth",
        y["points"].shape,
        "finite",
        torch.isfinite(y["points"]).float().mean(),
        "seconds",
        time.monotonic() - t,
    )


test()
