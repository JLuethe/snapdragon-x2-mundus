import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from release import SHOTS, prepare
from watch import snapshot


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.shot = SHOTS[1]
        self.scene = self.root / self.shot["slug"]
        self.scene.mkdir()
        img = self.scene / "panorama.png"
        Image.new("RGB", (3200, 1600)).save(img)
        (self.scene / "request.json").write_text(
            json.dumps(
                dict(
                    **self.shot,
                    views=42,
                    width=1920,
                    tokens=1200,
                    moves=4,
                    device="hybrid",
                    detail=True,
                    refine=3,
                    budget=2000000,
                    out="/private/path",
                )
            )
        )
        self.approved = {self.scene.name: hashlib.sha256(img.read_bytes()).hexdigest()}

    def test_unreviewed_local_only(self):
        with self.assertRaises(ValueError):
            prepare(self.root, {})
        self.assertIn(
            "02-fish-market/panorama.png", (self.root / "tour.html").read_text()
        )

    def test_safe_assets(self):
        files, space, summary = prepare(self.root, self.approved)
        self.assertEqual(len(files), 3)
        self.assertIn("Panorama only", summary[0])
        self.assertNotIn(
            "/private/path", files["seattle/02-fish-market/scene.json"].read_text()
        )
        self.assertNotIn(
            "02-fish-market/index.html", space["seattle/index.html"].decode()
        )

    def test_corrupt_geometry(self):
        previous = snapshot(self.root)
        walk = self.scene / "walk"
        walk.mkdir()
        (walk / "explore.html").write_text("bad")
        (walk / "surfaces.json").write_text('{"visible":1,"backing":0}')
        (walk / "waypoints.json").write_text("[]")
        (walk / "world.ply").write_text("truncated")
        self.assertNotEqual(previous, snapshot(self.root))
        with self.assertRaisesRegex(ValueError, "Wrong PLY"):
            prepare(self.root, self.approved)
