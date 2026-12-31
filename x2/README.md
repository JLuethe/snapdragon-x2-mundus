# Local prompt-to-scene generation

The X2 pipeline joins an optional Iris-360 Fast text prompt with Orb, MoGe-3, FastSplats, parts of the Mundus Dev camera planner and disocclusion shell, and a local WebGL 2 Gaussian viewer.

## Setup

Use sibling checkouts named [snapdragon-x2-iris-360](https://github.com/JLuethe/snapdragon-x2-iris-360) and [snapdragon-x2-mundus](https://github.com/JLuethe/snapdragon-x2-mundus). Run the [Mundus setup](../README.md#quick-start) and follow the [Iris X2 native setup](https://github.com/JLuethe/snapdragon-x2-iris-360/tree/main/x2). The Iris checkout supplies the shared GGML bridge and thermal guard. You can skip the Iris weights and its Python environment when reconstructing an existing panorama. The original CPU-only scene.py remains independent of the companion checkout and GGML.

The X2 scripts target ARM64 Linux on the Zenbook A16. They require a prepared GGML build, Turnip Vulkan, FastRPC and a Hexagon v81 runtime. The guard pauses at 63°C, resumes at 55°C and stops at 75°C. Other software and sensor lag may cause overshoot. Run one request at a time.

## Examples

From the Mundus repository root, generate a panorama and reconstruct it locally.

```bash
./x2/world 'A quiet plaza at sunrise with a stone fountain' \
  --iris hybrid --device hybrid --out output/plaza
./x2/status output/plaza
```

To repeat the measured Tuscan courtyard settings run `./x2/run-hybrid`. It writes to output/tuscany-x2. To start with an existing 2:1 equirectangular panorama, use a different folder.

```bash
./x2/world --image panorama.png --device hybrid \
  --width 1920 --tokens 1200 --budget 750000 \
  --refine 3 --moves 1 --detail --out output/detailed
```

Use an empty output folder. Repeat the same command after an interruption with the original inputs unchanged. The launcher checks the requested settings and reuses completed stages. It does not hash an image changed in place.

- `--iris` selects prompt generation on CPU or hybrid. The default is CPU. Only prompts use this option.
- `--device` selects cpu, HTP0 (default), Vulkan0 or hybrid for reconstruction. Hybrid sends MoGe attention projections to Hexagon and feed-forward graphs to Adreno. Attention itself, alignment and fusion run on CPU. The separate HTP0 option `--htp-mlp` groups projections with approximate tanh GELU.
- `--refine` enables up to three sparse depth passes on CPU. Default zero. This implementation covers the pinned MoGe sparse operations. CUDA equivalence has not been established.
- `--moves` requests up to four additional viewpoints from the Dev planner. The planner can return fewer positions. `--detail` increases shell faces from 192 to 384 pixels and the grid budget from 800,000 to 3.2 million cells.
- `--fast-only` skips backing and puts the viewer under fast/ instead of walk/.

Open walk/explore.html in a WebGL 2 browser. Drag to look, use WASD to move and Q/E to change height. Next viewpoint jumps to planned positions. The viewer bounds local movement and has no collision detection. The Texture button toggles reprojection onto visible surfaces. **The HTML embeds the source panorama.** Keep it private if the input is sensitive. The world.ply file stores degree-zero Gaussian colors and the smaller preview.html displays point centers.

## What was measured

The complete seed-7 workflow on Snapdragon X2 took 1 h 40 min 40 s including thermal pauses. Iris produced a 3200 × 1600 image in 94 min 38 s. Reconstruction at width 1920 took 277 seconds with 12 views and three refinement passes. Camera planning and backing took 81 seconds and packaging took 4 seconds. The highest sampled temperature was 74.9°C.

The courtyard has 750,000 initial Gaussians plus 445,180 backing Gaussians. A second camera was placed 2.34 m away in estimated scene units. Six faces at that position already had no pixels below half opacity before backing. On a separate Braunschweig test the same count fell from 2,211 to 871 of 393,216 pixels.

Coverage measures holes, not the accuracy of unseen geometry. This is a partial Mundus Dev port. The forward-only CPU renderer uses the disocclusion shell to place dim copies behind edges. Learned hidden-view filling, Difix refinement and differentiable Fornax optimization remain unavailable. Long moves can reveal missing or stretched surfaces.

## Extra occlusion coverage

For a fresh detailed run, set `X2_PATH_DETAIL=1` with `--detail` and one or more requested moves. The shell uses a 4.8 million cell budget and samples halfway to each planned stop. A CPU pass applies the Mundus hole mask to translated faces. It adds small background splats only when opposite neighbors have compatible depths and the candidate lies behind valid source geometry. The pass keeps them only if coverage improves without opening a new low-opacity pixel at those destinations. `walk/coverage.json` records before and after counts at destinations and at separate three-quarter positions.

This is an approximate depth-based fill. It cannot infer an unseen object's true appearance. FLUX Fill, Difix and differentiable Fornax training remain outside this CPU path. Use a fresh output folder when changing path detail. See the [Seattle tour and publisher](seattle/README.md).
