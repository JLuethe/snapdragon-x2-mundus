# Seattle, Day 28

**First deliverable** — A walkable view of Pike Place Market at blue hour. Start on wet cobblestones looking toward the red clock sign. Frame the street with flowers, fruit crates and a stalled truck. Leave enough open space to move and keep the infected in the middle distance.

The overnight run starts with the market and builds the remaining locations in order while time permits. Each is an independent 360° panorama and local 3D reconstruction. The zombies are static. The scenes do not share a coordinate system. Backing behind depth edges can hide gaps, but a long camera move can still reveal stretched or missing surfaces.

## Shot list

| Folder | Seed | Composition | What to inspect in 3D |
|---|---:|---|---|
| 01-pike-place | 28 | Rainy blue hour, red clock sign, orange tulips and reflections | Check sign lettering, zombie silhouettes and the space between truck and stalls. |
| 02-fish-market | 62 | Dawn inside the arcade, amber bulbs and silver salmon | Follow the open aisle and check columns against distant windows. |
| 03-post-alley | 103 | Midnight rain, gum wall, yellow bicycle and pink neon | Check fire escapes and the alley bend for broken depth. |
| 04-last-ferry | 194 | Late sun, ferry ramp, abandoned cars and the Great Wheel | Compare railings against the skyline and check the waterline. |
| 05-underground | 251 | Old bookshops, green columns, staircases and emergency lights | Check stair edges and sightlines through doorways. |
| 06-rooftops | 376 | Sunrise, rooftop garden and Elliott Bay | Inspect the horizon across the panorama seam. |
| 07-quarantine | 515 | Overcast street, medical tents, barriers and a yellow bus | Check barriers against the bus and the open street. |

## Results

### Pike Place Market

[![AI-generated Pike Place Market with red neon reflected in wet cobblestones and scattered figures along the waterfront](pike-place.jpg)](pike-place.png)

[Walk through Pike Place in your browser](https://jpluethe-snapdragon-x2-local-3d.static.hf.space/pike/index.html) · [Full 3200 × 1600 panorama](pike-place.png) · [3D PLY, settings and checksums](https://huggingface.co/datasets/Jpluethe/snapdragon-x2-local-3d/tree/main/seattle/01-pike-place)

The first scene took **1 h 53 min** on the A16, including cooling pauses. The highest sampled temperature was 74.8°C. Reconstruction used 42 views and three depth refinement passes. The result has **2,385,238 Gaussian splats** (2,000,000 initial and 385,238 backing) and four planned camera positions. The scene is fictional. The figures are static and the neon lettering is distorted.

### Fish Market

[![AI-generated market arcade with wooden columns and orange lanterns](fish-market.jpg)](https://huggingface.co/datasets/Jpluethe/snapdragon-x2-local-3d/resolve/main/seattle/02-fish-market/panorama.png)

[Full panorama and settings](https://huggingface.co/datasets/Jpluethe/snapdragon-x2-local-3d/tree/main/seattle/02-fish-market) · [Tour and current scene availability](seattle-results.md)

The panorama completed after an extended DSP response timeout and a later thermal stop. The [Iris recovery PR](https://github.com/JLuethe/snapdragon-x2-iris-360/pull/1) adds a watchdog for the outstanding HTP call. [Publishing notes](../x2/seattle/README.md) describe the review process.

## Reproduce the first scene

Follow the [X2 setup](../x2/README.md). From the repository root, run the following command with the full Pike Place prompt, including the shared ending. Each scene requires a separate output directory.

```bash
PROMPT="Pike Place Market, Seattle, at rainy blue hour. Facing the iconic glowing red neon PUBLIC MARKET CENTER rooftop sign with its round clock above the covered arcade. Standing in the broad wet cobblestone street. Abandoned flower stalls, bright orange tulips, scattered apples and broken crates along the curb. A stalled delivery truck to one side, old brick storefronts with striped awnings opposite. Warm lights reflected in puddles. A glimpse of Elliott Bay between buildings, storm clouds and distant smoke. Immersive photorealistic 360 degree panorama, eye level, sharp documentary photograph. A deserted Seattle after a zombie outbreak. A few distinct shambling adult zombies in torn raincoats spaced far apart in the middle distance. Clear open ground around the camera, realistic human scale, strong depth, crisp architectural details all around."
./x2/world "$PROMPT" --seed 28 --iris hybrid --device hybrid --width 1920 \
  --views 42 --tokens 1200 --refine 3 --budget 2000000 --moves 4 --detail \
  --out output/01-pike-place
```

1. Run Iris-360 Fast INT8 locally for eight steps at 3200 × 1600 using Oryon, Adreno and Hexagon. Save a rolling checkpoint every four blocks and keep completed step files.
2. Reconstruct at 1920 × 960 using 42 views, a target of 1,200 depth tokens per view, three depth refinement passes and 2 million initial Gaussian splats.
3. Request up to four additional camera positions and generate detailed backing. Package the PLY and offline WebGL viewer. The planner may return fewer positions.

If memory is limited, try the earlier courtyard settings of 12 views, 750,000 initial splats and one requested move in a fresh directory. Open `walk/explore.html` locally. Compare the starting view with the next planned viewpoint and inspect the panorama separately for image artifacts.

See [third-party terms](../THIRD_PARTY_NOTICES.md) for model licenses and credits. MIT covers independent integration code. No additional reuse license is granted here for example outputs.

## Overnight recovery on the A16

The local supervisor for this experiment watches the queue separately. The normal 63°C pause resumes after cooldown at or below 55°C. If the 75°C guard terminates a worker, the supervisor waits at least ten minutes and checks that all sensors remain at or below 55°C for the final two minutes. It allows two thermal restarts across the run. Recognized process crashes have a separate limit of two retries.

The supervisor preserves the morning cutoff. It reuses completed scenes and saved Iris checkpoints. Interrupted 3D stages may repeat. Manual stops, power loss, sensor errors, low disk space and reboots require review. These recovery rules are local to the overnight experiment. The standalone command above has no restart supervisor.

## Exact prompts

Append the shared ending to each scene prompt with one intervening space. Seeds are listed above.

### 01-pike-place

Pike Place Market, Seattle, at rainy blue hour. Facing the iconic glowing red neon PUBLIC MARKET CENTER rooftop sign with its round clock above the covered arcade. Standing in the broad wet cobblestone street. Abandoned flower stalls, bright orange tulips, scattered apples and broken crates along the curb. A stalled delivery truck to one side, old brick storefronts with striped awnings opposite. Warm lights reflected in puddles. A glimpse of Elliott Bay between buildings, storm clouds and distant smoke.

### 02-fish-market

Inside the long covered fish market arcade at Seattle Pike Place Market, just before sunrise. A wide empty central aisle, old timber columns, rows of hanging amber bulbs, abandoned ice counters with silver salmon, colorful produce stalls, red enamel scales, old tiled floor. Cool shafts of dawn light through tall west windows overlooking Elliott Bay.

### 03-post-alley

Seattle Post Alley at midnight in the rain. Tall red brick walls covered in colorful patches of chewing gum, metal fire escapes, narrow stairways, a mustard yellow bicycle leaning on a wall, old iron streetlamps, puddles reflecting pink neon, a distant abandoned ambulance. A bend in the wide alley reveals the market above.

### 04-last-ferry

Seattle waterfront ferry terminal in late afternoon. Standing on a wide pier beside a huge docked green and white car ferry with its ramp down. Abandoned cars queued along the far side, scattered suitcases, railings and orange life rings. The Seattle skyline behind us and the Great Wheel along the waterfront. Golden sunlight breaks through dark clouds over Elliott Bay.

### 05-underground

Below Pike Place Market, Seattle. An abandoned underground shopping arcade, broad wooden staircases, multiple intersecting hallways, vintage bookshops with dusty windows, a locked iron gate, discarded luggage. Deep green painted steel columns and warm emergency lights, daylight spilling through an open doorway.

### 06-rooftops

Wide rooftop garden at Pike Place Market at sunrise. Overgrown raised beds, wooden benches, abandoned radio equipment, the back of the neon sign. Views of the Seattle waterfront, Great Wheel, downtown high rises and the mountains across Elliott Bay. Soft golden sunlight and thin drifting smoke.

### 07-quarantine

Broad Seattle street at the far end of Pike Place Market under overcast daylight. A deserted quarantine checkpoint, overturned metal crowd barriers, white medical tents, an abandoned yellow city bus, wet pavement and red brick buildings.

### Shared ending

Immersive photorealistic 360 degree panorama, eye level, sharp documentary photograph. A deserted Seattle after a zombie outbreak. A few distinct shambling adult zombies in torn raincoats spaced far apart in the middle distance. Clear open ground around the camera, realistic human scale, strong depth, crisp architectural details all around.
