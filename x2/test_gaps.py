import unittest
import torch
from gaps import candidates, append_backing


class GapTest(unittest.TestCase):
    def test_background(self):
        n = 32
        k = torch.tensor([[16.0, 0, 16], [0, 16, 16], [0, 0, 1]])
        rgb = torch.full((n, n, 3), 0.35)
        z = torch.full((n, n), 6.0)
        a = torch.ones(n, n)
        a[15:17, 15:17] = 0
        z[15:17, 15:17] = 0
        src = dict(
            distance=torch.ones(32, 64), valid=torch.ones(32, 64, dtype=torch.bool)
        )

        def get():
            return candidates(rgb, z, a, torch.eye(4), k, src)

        part = get()
        self.assertEqual(len(part[0]), 4)
        self.assertTrue(torch.allclose(part[1], torch.full((4, 3), 0.35)))
        scene = {
            k: torch.zeros((1, *sh))
            for k, sh in dict(
                means=(3,),
                quats=(4,),
                opacities=(),
                scales=(3,),
                sh0=(1, 3),
                shN=(0, 3),
            ).items()
        }
        result, count = append_backing(scene, [part])
        self.assertEqual(count, 4)
        self.assertTrue(
            all(len(t) == 5 and torch.isfinite(t).all() for t in result.values())
        )
        src["distance"].fill_(7)
        self.assertIsNone(get())
        src["distance"].fill_(1)
        a.zero_()
        self.assertIsNone(get())
        a.fill_(1)
        self.assertIsNone(get())


if __name__ == "__main__":
    unittest.main()
