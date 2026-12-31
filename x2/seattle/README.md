# Seattle tour and release checks

[Open the tour](https://jpluethe-snapdragon-x2-local-3d.static.hf.space/seattle/index.html). The selector switches between independent local coordinate systems. It unloads the previous viewer to limit GPU memory use. It does not connect streets into a shared mesh.

The seven requests in `shots.json` use the [X2 command](../README.md). The source folder is the shot slug, with an optional reconstruction in a sibling folder ending in `-lite`. The publisher targets the existing Jpluethe Space and dataset and the generated results file on JLuethe's GitHub repository. The original courtyard and Pike Place releases stay in their original locations.

## Local preparation

Run on the A16 with access to the generated files. Use the Mundus virtual environment. In the run directory, `reviewed.json` maps each reviewed scene slug to the SHA-256 of its panorama. Review the actual output for publication and model license compliance before recording its hash. A changed or unreviewed panorama stays local.

From the repository root, prepare a local `tour.html` and stage reviewed artifacts.

```bash
.venv/bin/python x2/seattle/release.py output/seattle-night
```

The publisher checks image integrity, prompt, seed, PLY layout, finite values, camera data and the geometry buffer size. A panorama can be released while reconstruction continues. The browser opens a complete viewer only after `walk/explore.html` exists. The checks do not establish the accuracy of unseen surfaces.

## Publish

With the appropriate HF and GitHub CLI accounts, append `--publish` to the preparation command. This makes public commits. The dataset is verified before the Space and both are verified before the GitHub index. Only explicit release assets are uploaded. New revisions use remote parent or blob checks. Re-running skips identical data and can finish an interrupted publication. Use a complete run directory to preserve all previous releases.

For bounded monitoring on Linux, pass the run folder and a future Unix timestamp to `x2/seattle/watch-releases`. This uses a user service on the rendering computer. It checks every two minutes, defers starting above 55°C, and retries failed transfers. `systemctl --user stop seattle-releases` stops the watcher. Inspect `journalctl --user -u seattle-releases` for results. The publisher never starts a render.

## Validation

Run `../../.venv/bin/python -m unittest test_release` from this directory. Check the hosted tour in a WebGL 2 browser after a release. Model weights and generated assets are excluded from the integration code's MIT grant. See [notices](../../THIRD_PARTY_NOTICES.md).
