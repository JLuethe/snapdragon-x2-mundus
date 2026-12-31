"""Build the local tour and publish reviewed synthetic scenes from the A16."""

import argparse
import base64
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOTS = json.loads((HERE / "shots.json").read_text())
SITE = "https://jpluethe-snapdragon-x2-local-3d.static.hf.space"
HUB = "https://huggingface.co/datasets/Jpluethe/snapdragon-x2-local-3d"
REPO = "Jpluethe/snapdragon-x2-local-3d"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(p, text):
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(text)
    tmp.replace(p)


def pack(walk, dest, shot, image):
    import numpy as np

    ply = walk / "world.ply"
    surfaces = json.loads((walk / "surfaces.json").read_text())
    n = surfaces["visible"] + surfaces["backing"]
    stops = json.loads((walk / "waypoints.json").read_text())
    if not 0 < n <= 8_000_000 or any(
        len(p) != 3 or not all(map(math.isfinite, p)) for p in stops
    ):
        raise ValueError("Invalid count or waypoints")
    with ply.open("rb") as f:
        if [f.readline() for _ in range(3)] != [
            b"ply\n",
            b"format binary_little_endian 1.0\n",
            f"element vertex {n}\n".encode(),
        ]:
            raise ValueError("Wrong PLY header")
        for _ in range(17):
            if not f.readline().startswith(b"property float "):
                raise ValueError("Unexpected PLY schema")
        if f.readline() != b"end_header\n" or ply.stat().st_size != f.tell() + 68 * n:
            raise ValueError("Incomplete geometry")
        while len(a := np.fromfile(f, dtype="<f4", count=65536)):
            if not np.isfinite(a).all():
                raise ValueError("Non-finite geometry")
    binary = dest / "scene.bin"
    near = None
    with (walk / "explore.html").open("rb") as f:
        for line in f:
            if line.startswith(b"const count="):
                match = re.search(rb"count=(\d+),near=([^,]+)", line)
                if not match or int(match[1]) != n:
                    raise ValueError("Viewer count mismatch")
                near = float(match[2])
            if line.startswith(b"const raw=atob("):
                if not near or not math.isfinite(near):
                    raise ValueError("Invalid scene scale")
                data = base64.b64decode(line.split(b"'")[1], validate=True)
                if len(data) != 64 * n:
                    raise ValueError("Incomplete packed scene")
                binary.write_bytes(data)
                break
        else:
            raise ValueError("Missing packed scene")
    html = (HERE / "scene.html").read_text()
    for k, v in dict(
        TITLE=shot["title"],
        COUNT=n,
        LABEL=f"{n:,}",
        NEAR=near,
        VISIBLE=surfaces["visible"],
        STOPS=json.dumps(stops, allow_nan=False),
        SIZE=math.ceil((64 * n + image.stat().st_size) / 1e6),
    ).items():
        html = html.replace(f"__{k}__", str(v))
    atomic(dest / "index.html", html)
    return dict(**surfaces, waypoints=stops)


def tour(rows):
    return (
        (HERE / "tour.html")
        .read_text()
        .replace("__SCENES__", json.dumps(rows).replace("<", "\\u003c"))
    )


def prepare(root, approved):
    from PIL import Image

    dataset, space = {}, {}
    local, public, summary = [], [], []
    for shot in SHOTS:
        key = shot["slug"]
        parent = root / key
        image = parent / "panorama.png"
        row = dict(slug=key, title=shot["title"])
        local.append(row.copy())
        public.append(row.copy())
        if not image.exists():
            continue
        folder = parent
        if (root / (key + "-lite") / "walk/explore.html").is_file():
            folder = root / (key + "-lite")
        walk = folder / "walk"
        complete = (walk / "explore.html").is_file()
        local[-1]["image"] = key + "/panorama.png"
        if complete:
            local[-1]["walk"] = folder.name + "/walk/explore.html"
        signature = sha(image)
        if approved.get(key) != signature:
            print("Awaiting visual review", key, signature, flush=True)
            continue
        req = json.loads((parent / "request.json").read_text())
        if req["seed"] != shot["seed"] or req["prompt"] != shot["prompt"]:
            raise ValueError("Wrong prompt or seed")
        with Image.open(image) as im:
            if im.size != (3200, 1600):
                raise ValueError("Unexpected image size")
            im.verify()
        prefix = f"seattle/{key}/"
        dest = root / "release" / key
        dest.mkdir(exist_ok=True, parents=True)
        public[-1]["image"] = key + "/panorama.png"
        space[prefix + "panorama.png"] = image
        files = [image]
        info = dict(**shot, ai_generated=True, panorama_size=[3200, 1600])
        if complete:
            req = json.loads((folder / "request.json").read_text())
            info.update(
                {
                    k: req[k]
                    for k in (
                        "views",
                        "width",
                        "refine",
                        "budget",
                        "tokens",
                        "moves",
                        "device",
                        "detail",
                    )
                }
            )
            info.update(pack(walk, dest, shot, image))
            if (walk / "coverage.json").exists():
                info["coverage"] = json.loads((walk / "coverage.json").read_text())
            files.append(walk / "world.ply")
            public[-1]["walk"] = key + "/index.html"
            for name in ("index.html", "scene.bin"):
                space[prefix + name] = dest / name
        if key != "01-pike-place":
            atomic(
                dest / "scene.json", json.dumps(info, indent=2, allow_nan=False) + "\n"
            )
            files.append(dest / "scene.json")
            atomic(dest / "SHA256SUMS", "".join(f"{sha(p)}  {p.name}\n" for p in files))
            files.append(dest / "SHA256SUMS")
            dataset.update({prefix + p.name: p for p in files})
        else:
            # Preserve the original release rather than duplicating its large Space assets.
            for k in list(space):
                if k.startswith(prefix):
                    del space[k]
            public[-1].update(image="../pike/panorama.png", walk="../pike/index.html")
        label = (
            f"{info['visible'] + info['backing']:,} splats"
            if complete
            else "Panorama only"
        )
        summary.append(
            f"- [{shot['title']}]({HUB}/tree/main/{prefix.rstrip('/')}) · {label}"
        )
    atomic(root / "tour.html", tour(local))
    if not summary:
        raise ValueError("No reviewed assets")
    space["seattle/index.html"] = tour(public).encode()
    return dataset, space, summary


def digest(value):
    return sha(value) if isinstance(value, Path) else hashlib.sha256(value).hexdigest()


def publish(kind, files, summary):
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

    api = HfApi()
    if api.whoami()["name"].lower() != "jpluethe":
        raise ValueError("Wrong publisher")
    opts = dict(repo_id=REPO, repo_type=kind)
    repo = api.repo_info(**opts, files_metadata=True)
    read = lambda path, rev: Path(
        hf_hub_download(**opts, filename=path, revision=rev)
    ).read_bytes()
    if kind == "space":
        home = read("index.html", repo.sha).decode()
        if 'href="seattle/index.html"' not in home:
            if "</nav>" not in home:
                raise ValueError("Space layout changed")
            files["index.html"] = home.replace(
                "</nav>", '<a href="seattle/index.html">Seattle tour →</a></nav>', 1
            ).encode()
    card = read("README.md", repo.sha).decode()
    a, b = "<!-- seattle-begin -->", "<!-- seattle-end -->"
    if card.count(a) != card.count(b) or card.count(a) > 1:
        raise ValueError("Ambiguous release section")
    block = (
        a
        + "\n\n### [Explore the Seattle tour]("
        + SITE
        + "/seattle/index.html)\n\nEach stop opens separately. The same AI disclosure, credits and asset terms above apply.\n\n"
        + "\n".join(summary)
        + "\n\n"
        + b
    )
    card = (
        card[: card.index(a)] + block + card[card.index(b) + len(b) :]
        if a in card
        else card.rstrip() + "\n\n" + block + "\n"
    )
    files["README.md"] = card.encode()

    def matches(f, source, rev):
        if not f:
            return False
        if f.lfs:
            return f.lfs.sha256 == digest(source)
        return hashlib.sha256(read(f.rfilename, rev)).hexdigest() == digest(source)

    old = {s.rfilename: s for s in repo.siblings}
    for k in old:
        if (
            k.startswith("seattle/")
            and k.endswith(("/world.ply", "/scene.bin"))
            and k not in files
            and not k.startswith("seattle/01-pike-place/")
        ):
            raise ValueError("Refusing to downgrade published geometry")
    ops = [
        CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
        for k, v in files.items()
        if not matches(old.get(k), v, repo.sha)
    ]
    if not ops:
        print(kind, "already verified")
        return
    c = api.create_commit(
        **opts,
        operations=ops,
        parent_commit=repo.sha,
        commit_message="Refresh reviewed Seattle scenes and tour",
    )
    latest = api.repo_info(**opts, revision=c.oid, files_metadata=True)
    remote = {s.rfilename: s for s in latest.siblings}
    for k, v in files.items():
        if not matches(remote.get(k), v, c.oid):
            raise RuntimeError(f"Verification failed: {k}")
    print("Verified", c.commit_url, flush=True)


def publish_index(summary):
    # Update just the generated index, even if the local checkout has other edits.
    # The GitHub contents API rejects writes based on a stale blob SHA.
    path = "docs/seattle-results.md"
    endpoint = "repos/JLuethe/snapdragon-x2-mundus/contents/" + path

    def read_index():
        return json.loads(
            subprocess.check_output(["gh", "api", endpoint + "?ref=main"])
        )

    current = read_index()
    header = "<!-- generated by x2/seattle/release.py -->"
    old = base64.b64decode(current["content"]).decode()
    if not old.startswith(header):
        raise ValueError("Refusing to replace a manually maintained index")
    body = (
        header
        + "\n# Seattle, Day 28\n\n[Explore the tour]("
        + SITE
        + "/seattle/index.html) · [Build notes](seattle-day-28.md)\n\n"
    )
    body += (
        "AI-generated research examples. Each location loads separately. The figures are static and hidden surfaces are approximate. [Asset terms and credits]("
        + HUB
        + "#scene-assets) apply.\n\n"
    )
    body += "\n".join(summary) + "\n"
    if body == old:
        print("GitHub index already verified")
        return
    payload = dict(
        message="Refresh verified Seattle release links",
        branch="main",
        content=base64.b64encode(body.encode()).decode(),
        sha=current["sha"],
    )
    subprocess.run(
        ["gh", "api", "--method", "PUT", endpoint, "--input", "-", "--silent"],
        input=json.dumps(payload),
        text=True,
        check=True,
    )
    if base64.b64decode(read_index()["content"]).decode() != body:
        raise RuntimeError("Public index verification failed")
    print("GitHub release index verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    dataset, space, summary = prepare(
        root, json.loads((root / "reviewed.json").read_text())
    )
    print(*summary, sep="\n", flush=True)
    if args.publish:
        publish("dataset", dataset, summary)
        publish("space", space, summary)
        publish_index(summary)
