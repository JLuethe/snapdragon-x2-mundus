"""Run beside the queue on the rendering host. Publish only reviewed inputs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from release import SHOTS, HERE, atomic


def snapshot(root):
    inputs = [
        root / "reviewed.json",
        HERE / "release.py",
        HERE / "watch.py",
        HERE / "scene.html",
        HERE / "tour.html",
        HERE / "shots.json",
    ]
    for scene in SHOTS:
        for suffix in ("", "-lite"):
            p = root / (scene["slug"] + suffix)
            inputs.extend(
                (
                    p / "panorama.png",
                    p / "walk/explore.html",
                    p / "walk/world.ply",
                    p / "walk/coverage.json",
                )
            )
    return repr(
        [
            (str(p), p.stat().st_mtime_ns, p.stat().st_size)
            for p in inputs
            if p.is_file()
        ]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "--until", type=int, required=True, help="Stop at this Unix timestamp"
    )
    args = ap.parse_args()
    root = args.root.resolve()
    state = root / "published.state"
    while time.time() < args.until and not (root / "STOP").exists():
        try:
            current = snapshot(root)
            if not state.exists() or state.read_text() != current:
                # Keep hashing and uploads on one efficiency core. The render guard
                # continues to observe every thermal zone independently.
                temps = [
                    int(p.read_text())
                    for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")
                ]
                if (
                    len(temps) >= 90
                    and max(temps) <= 55000
                    and (root / "reviewed.json").exists()
                ):
                    subprocess.run(
                        [
                            sys.executable,
                            str(HERE / "release.py"),
                            str(root),
                            "--publish",
                        ],
                        check=True,
                        timeout=1200,
                        env=dict(
                            os.environ,
                            OPENBLAS_NUM_THREADS="1",
                            HF_HUB_DISABLE_PROGRESS_BARS="1",
                        ),
                    )
                    atomic(state, current)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print("Publication deferred", exc, flush=True)
        time.sleep(120)


if __name__ == "__main__":
    main()
