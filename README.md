# Mundus panorama reconstruction on Snapdragon X2

**License** — [MIT](LICENSE) covers independent contributions only. [Third-party terms](THIRD_PARTY_NOTICES.md) apply to upstream components, modifications and model weights.

Generate a local Gaussian scene from a panorama or a prompt on ARM64 Linux. The [hybrid X2 pipeline](x2/README.md) uses the companion Iris-360 project for prompt generation. The standalone CPU quick start below takes a 2:1 panorama directly.

[**Explore Seattle in the browser**](https://jpluethe-snapdragon-x2-local-3d.static.hf.space/seattle/index.html) · [Reviewed downloads](docs/seattle-results.md)

[Seattle, Day 28](docs/seattle-day-28.md) documents a seven-scene experiment with 42 reconstruction views and a target of two million initial splats per scene.

[![Pike Place Market at blue hour, an AI-generated panorama](docs/pike-place.jpg)](docs/seattle-day-28.md#pike-place-market)

**Pike Place Market** · [Walk through in 3D](https://jpluethe-snapdragon-x2-local-3d.static.hf.space/pike/index.html) · [Full panorama](docs/pike-place.png) · [3D scene and measurements](docs/seattle-day-28.md#pike-place-market)

## Tuscan courtyard

![AI-generated courtyard in the local Gaussian viewer](docs/courtyard.jpg)

The hybrid pipeline produced **1,195,180 Gaussian splats** from a text prompt in **1 hour 40 minutes 40 seconds** on an ASUS Zenbook A16. This includes 94 minutes 38 seconds for the panorama. The viewer supports local camera motion and a planned second viewpoint. The Dev disocclusion shell adds backing behind edges. Learned reconstruction of unseen objects remains unavailable.

See [X2 setup and commands](x2/README.md) for the hardware requirements, measurements and limitations.

## Quick start

Install Git, curl, uv and a C++ compiler. Setup uses Python 3.12, fetches pinned upstream sources, applies two CPU patches and verifies a 1.48 GB depth checkpoint. Microsoft licenses the [MoGe-3 depth weights](https://huggingface.co/microsoft/moge-3-vitl) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Review the [third-party terms](THIRD_PARTY_NOTICES.md) before downloading.

```bash
git clone https://github.com/JLuethe/snapdragon-x2-mundus.git
cd snapdragon-x2-mundus
./setup.sh
./env.sh scene.py --views 12 --tokens 384 --width 640 --budget 50000 --out smoke
```

This uses the Braunschweig sample from Microsoft MoGe. Open `smoke/preview.html` in a browser. Drag to look around, use WASD for small movements and click Reset to return to the camera. The preview draws colored points. Open `smoke/world.ply` in a Gaussian splat viewer to see splat shape and opacity.

### Reconstruct your own panorama

```bash
./env.sh scene.py /path/to/360.jpg --views 12 --width 1280 --tokens 1200 --budget 1000000 --out my-scene
```

Choose a new output directory to preserve previous results. Inference runs offline after setup. Use `./env.sh scene.py --help` for options.

## Measurements

Single runs on the same sample using 10 CPU threads on Snapdragon X2 Elite Extreme. Times exclude Python imports and HTML creation.

| Resolution | Views | Tokens per view | Splats | Seconds | Peak process memory |
|---|---:|---:|---:|---:|---:|
| 640 × 320 | 12 | 384 | 50,000 | 9.72 | 2.06 GiB |
| 1024 × 512 | 42 | 576 | 250,000 | 37.93 | 3.36 GiB |
| 1280 × 640 | 12 | 1200 | 1,000,000 | 31.87 | 2.79 GiB |

The 250,000-splat run saved tensors and exported PLY separately. The other timings include PLY export. Fewer views reduce depth work and overlap. These runs vary several settings at once and do not establish a quality ranking.

## How it works

[Orb](https://github.com/speridlabs/orb) splits the panorama into perspective views, estimates geometry with [MoGe-3](https://github.com/microsoft/MoGe), aligns depths and fuses the results. Mundus FastSplats lays out the Gaussian splats. A local PLY writer replaces the Fornax export step.

The CPU path uses FP32, a batch size of one and zero sparse refinement steps to avoid FlexGEMM. Refiner and autocast warnings are expected. Depth edges and fine details can show errors. Stay near the original viewpoint. No comparison against a CUDA reference has been performed.

## Upstream components

The Orb patch enables CPU loading and disables the sparse refiner on CPU. It is distributed under the [Orb terms](licenses/Orb.md). The MoGe patch defers the sparse module import until refinement is enabled. See [Microsoft's notices](licenses/MoGe.txt).

The setup script downloads [Mundus](licenses/Mundus.md), [Iris-360](https://github.com/speridlabs/iris-360/blob/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e/LICENSE.md) for its logging module, and [the MoGe-3 checkpoint from Sperid’s mirror](https://huggingface.co/speridlabs/mundus-dev/tree/main/moge-3-vitl). Model weights and upstream sample images are excluded. The README preview shows a locally generated scene.
