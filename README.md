# Mundus panorama reconstruction on Snapdragon X2

**License** — [MIT](LICENSE) covers independent contributions only. [Third-party terms](THIRD_PARTY_NOTICES.md) apply to upstream components, modifications and model weights.

Turn a 360° panorama into a Gaussian splat PLY file on ARM64 Linux using the CPU. This independent experiment runs the reconstruction stage of [Mundus Dev Fast](https://github.com/speridlabs/mundus-dev) on an ASUS Zenbook A16. It also creates a self-contained HTML preview.

Start with a full spherical, equirectangular image whose width is twice its height. The original Mundus pipeline can use [Iris-360](https://github.com/speridlabs/iris-360) to generate that image from text or photos. This port skips generation and takes the panorama directly. It does not fill in surfaces hidden from the camera.

## Quick start

Install Git, curl, uv and a C++ compiler. Setup uses Python 3.12, fetches pinned upstream sources, applies two CPU patches and verifies a 1.48 GB depth checkpoint. Review the upstream terms below before downloading.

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

The setup script downloads [Mundus](licenses/Mundus.md), [Iris-360](https://github.com/speridlabs/iris-360/blob/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e/LICENSE.md) for its logging module, and [the MoGe-3 checkpoint and its terms](https://huggingface.co/speridlabs/mundus-dev/tree/main/moge-3-vitl). Model weights and sample images are excluded from this repository.
