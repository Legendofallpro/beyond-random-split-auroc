"""Prototype fused Metal kernels (tools/physics_metal.py) vs the float64 CPU reference. Skipped without MPS."""
import unittest

import numpy as np

from tools import physics_metal as pm
from tools import physics_model as m


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@unittest.skipUnless(pm.available(), "needs Apple MPS with torch.mps.compile_shader")
class MetalKernels(unittest.TestCase):
    cfg = m.make_config("t", 78e9, 4e9, 10.0, ("sparse", 0.5, 0.5), n_freq=16, scene_half=0.2, image_half=0.2, n_pix=16)

    def test_forward_and_backproject_match_float64_like_the_old_gpu_path(self):
        sc, _ = m.make_scene("none", self.cfg, 3, 4, params={"step": 0.02})
        ref = m.forward(sc, self.cfg)
        fm, fg = pm.forward_metal(sc, self.cfg), m.forward_gpu(sc, self.cfg)
        self.assertLess(rel(fm, ref), 6e-3)
        self.assertLess(rel(fm, ref), 2 * rel(fg, ref) + 1e-4)          # no worse than the torch-MPS path
        im_ref = m.backproject(ref, self.cfg)
        self.assertLess(rel(pm.backproject_metal(ref, self.cfg), im_ref), 6e-3)
        self.assertLess(rel(pm.backproject_metal(fm, self.cfg), im_ref), 8e-3)

    def test_backfacing_facets_contribute_nothing(self):
        sc, _ = m.make_scene("none", self.cfg, 3, 4, params={"step": 0.02})
        flipped = [a.copy() for a in sc]; flipped[1][:] = (0.0, 0.0, 1.0)    # every normal points away from the array
        np.testing.assert_array_equal(pm.forward_metal(flipped, self.cfg), 0)


if __name__ == "__main__":
    unittest.main()
