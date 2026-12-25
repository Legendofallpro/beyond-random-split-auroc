"""Unit tests for tools/physics_cuda_exact.py (Task C): exact C++/CUDA kernels and pure-PyTorch exact fallback vs
float64 CPU reference and Apple Metal exact kernels (rel-L2 <= 1e-4)."""
import unittest

import numpy as np

from tools import physics_cuda_exact as pcx
from tools import physics_metal_exact as pmx
from tools import physics_model as m
from tools import physics_study4 as s4
from tools import physics_study4_geometry as geo
from tools import physics_study5_geometry as g5
from tools import physics_study5_metal as pm5
from tools import physics_study6_geometry as g6

F = 78e9
needs_metal = unittest.skipUnless(pmx.available(), "needs Apple MPS with torch.mps.compile_shader")
needs_cpp = unittest.skipUnless(pcx.cpp_cpu_available(), "needs C++ compiler for load_inline host harness")
needs_cuda = unittest.skipUnless(pcx.available(), "needs NVIDIA CUDA")


def rel_err(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


class ExactCudaAndCppKernels(unittest.TestCase):
    cfg = m.make_config("t_cuda", F, 4e9, 15.0, ("sparse", 1.0, 1.0), n_freq=16, scene_half=0.6, image_half=0.6, n_pix=16)

    def setUp(self):
        # Subsample elements to 96 so float64 CPU reference is fast while exercising full 15 m range precision
        self.cfg_sub = dict(self.cfg)
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(self.cfg["elements"]), min(96, len(self.cfg["elements"])), replace=False))
        self.cfg_sub["elements"] = self.cfg["elements"][idx]

    def test_module_aliases_exist_for_drop_in_compatibility(self):
        self.assertIs(pcx.forward_metal, pcx.forward_cuda)
        self.assertIs(pcx.backproject_metal, pcx.backproject_cuda)
        self.assertIs(pcx.ground_forward_metal, pcx.ground_forward_cuda)

    def test_torch_exact_matches_float64_within_1e_4_at_8_15_25m(self):
        for R, mode_name in ((25.0, "front_vertical"), (15.0, "front_diagonal"), (8.0, "side_leg")):
            cfg = dict(self.cfg_sub, range=R)
            sc, _ = geo.make_scene_b("rifle", cfg, 11, 22, mode_name, yaw_deg=7.5)
            sc_sub = [a[::4] for a in sc]
            ref_f = m.forward(sc_sub, cfg)
            got_f = pcx.forward_cuda(sc_sub, cfg, device="cpu", mode="torch")
            self.assertEqual(got_f.dtype, np.complex64)
            self.assertEqual(got_f.shape, ref_f.shape)
            self.assertLess(rel_err(got_f, ref_f), 1e-4, msg=f"forward torch exact at R={R}")

            ref_b = m.backproject(ref_f, cfg)
            got_b = pcx.backproject_cuda(ref_f, cfg, device="cpu", mode="torch")
            self.assertEqual(got_b.dtype, np.complex128)
            self.assertEqual(got_b.shape, (cfg["n_pix"], cfg["n_pix"]))
            self.assertLess(rel_err(got_b, ref_b), 1e-4, msg=f"backproject torch exact at R={R}")

    @needs_cpp
    def test_cpp_kernel_matches_float64_and_torch_within_1e_4(self):
        for R in (25.0, 15.0, 8.0):
            cfg = dict(self.cfg_sub, range=R)
            sc, _ = geo.make_scene_b("crutch", cfg, 15, 27, "side_leg", yaw_deg=-12.0)
            sc_sub = [a[::4] for a in sc]
            ref_f = m.forward(sc_sub, cfg)
            cpp_f = pcx.forward_cuda(sc_sub, cfg, device="cpu", mode="cpp")
            tor_f = pcx.forward_cuda(sc_sub, cfg, device="cpu", mode="torch")
            self.assertLess(rel_err(cpp_f, ref_f), 1e-4, msg=f"cpp forward vs float64 at R={R}")
            self.assertLess(rel_err(cpp_f, tor_f), 2e-5, msg=f"cpp forward vs torch at R={R}")

            ref_b = m.backproject(ref_f, cfg)
            cpp_b = pcx.backproject_cuda(ref_f, cfg, device="cpu", mode="cpp")
            tor_b = pcx.backproject_cuda(ref_f, cfg, device="cpu", mode="torch")
            self.assertLess(rel_err(cpp_b, ref_b), 1e-4, msg=f"cpp bp vs float64 at R={R}")
            self.assertLess(rel_err(cpp_b, tor_b), 2e-5, msg=f"cpp bp vs torch at R={R}")

    @needs_cpp
    def test_3d_depth_slices_match_float64(self):
        cfg = dict(self.cfg_sub, range=8.0, n_pix=9, grid=np.linspace(-0.6, 0.6, 9))
        sc, _ = g6.make_scene_b6("rifle", cfg, 9, 14, "front_vertical", yaw_deg=45.0, phi_half=g6.PHI_HALF_FULL)
        sc_sub = [a[::5] for a in sc]
        data = pcx.forward_cuda(sc_sub, cfg, device="cpu", mode="cpp")
        offs = g6.depth_offsets()
        imgs_cpp = g6.backproject_slices(data, cfg, lambda d, c, pix=None: pcx.backproject_cuda(d, c, pix=pix, device="cpu", mode="cpp"), offs)
        imgs_cpu = g6.backproject_slices(data, cfg, lambda d, c, pix=None: m.backproject(d, c, pix=pix), offs)
        for j in range(len(offs)):
            self.assertLess(rel_err(imgs_cpp[j], imgs_cpu[j]), 1e-4, msg=f"slice {j}")
        np.testing.assert_array_equal(imgs_cpp[4], pcx.backproject_cuda(data, cfg, device="cpu", mode="cpp"))

    @needs_cpp
    def test_ground_forward_matches_float64_cpu_within_1e_4(self):
        for R, eps in ((25.0, 4.2), (8.0, 5.8)):
            cfg = dict(self.cfg_sub, range=R)
            gr = {"eps_r": eps, "y_ground": g5.GROUND_Y}
            sc, _ = g5.make_scene_s5("rifle", cfg, 3, 4, "front_diagonal", 5.0, factors={"ground": gr})
            sc_sub = [a[::4] for a in sc]
            ref_g = g5.ground_forward_cpu(sc_sub, cfg, gr)
            cpp_g = pcx.ground_forward_cuda(sc_sub, cfg, gr, device="cpu", mode="cpp")
            tor_g = pcx.ground_forward_cuda(sc_sub, cfg, gr, device="cpu", mode="torch")
            self.assertEqual(cpp_g.dtype, np.complex64)
            self.assertLess(rel_err(cpp_g, ref_g), 1e-4, msg=f"cpp ground vs float64 at R={R}")
            self.assertLess(rel_err(tor_g, ref_g), 1e-4, msg=f"torch ground vs float64 at R={R}")
            self.assertLess(rel_err(cpp_g, tor_g), 2e-5)

    @needs_metal
    @needs_cpp
    def test_cpp_and_torch_match_apple_metal_exact_within_1e_4(self):
        cfg = dict(self.cfg_sub, range=15.0)
        sc, _ = geo.make_scene_b("shotgun", cfg, 21, 34, "front_vertical", yaw_deg=11.0)
        sc_sub = [a[::3] for a in sc]
        met_f = pmx.forward_metal(sc_sub, cfg)
        cpp_f = pcx.forward_cuda(sc_sub, cfg, device="cpu", mode="cpp")
        self.assertLess(rel_err(cpp_f, met_f), 1e-4)

        met_b = pmx.backproject_metal(met_f, cfg)
        cpp_b = pcx.backproject_cuda(met_f, cfg, device="cpu", mode="cpp")
        self.assertLess(rel_err(cpp_b, met_b), 1e-4)

        gr = {"eps_r": 5.0, "y_ground": g5.GROUND_Y}
        met_g = pm5.ground_forward_metal(sc_sub, cfg, gr)
        cpp_g = pcx.ground_forward_cuda(sc_sub, cfg, gr, device="cpu", mode="cpp")
        self.assertLess(rel_err(cpp_g, met_g), 1e-4)

    def test_backfacing_facets_and_assertions(self):
        cfg = self.cfg_sub
        sc, _ = m.make_scene("none", cfg, 3, 4, params={"step": 0.02})
        flipped = [a.copy() for a in sc]
        flipped[1][:] = (0.0, 0.0, 1.0)
        np.testing.assert_array_equal(pcx.forward_cuda(flipped, cfg, device="cpu", mode="torch"), 0)
        if pcx.cpp_cpu_available():
            np.testing.assert_array_equal(pcx.forward_cuda(flipped, cfg, device="cpu", mode="cpp"), 0)

        bad_el = dict(cfg, elements=cfg["elements"].copy())
        bad_el["elements"][0, 2] = 0.1
        with self.assertRaises(AssertionError):
            pcx.forward_cuda(sc, bad_el, device="cpu", mode="torch")

        bad_fr = dict(cfg, freqs=cfg["freqs"].copy())
        bad_fr["freqs"][-1] += 1e7
        with self.assertRaises(AssertionError):
            pcx.forward_cuda(sc, bad_fr, device="cpu", mode="torch")


class CudaGateTests(unittest.TestCase):
    def test_only_nvidia_cuda_gate_authorizes_study_use(self):
        from tools import physics_cuda_gate as gate
        self.assertFalse(gate.study_use_authorized("cpu", "cpp", True))
        self.assertFalse(gate.study_use_authorized("cpu", "torch", True))
        self.assertFalse(gate.study_use_authorized("cuda", "torch", True))
        self.assertFalse(gate.study_use_authorized("cuda", "cuda", False))
        self.assertTrue(gate.study_use_authorized("cuda", "cuda", True))

    def test_gate_scenes_and_verification_pass_and_detect_perturbation(self):
        import tempfile
        from pathlib import Path
        from tools import physics_cuda_gate as gate

        specs = gate.gate_scene_specs()
        self.assertEqual(len(specs), 12)
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            gate.save_references(ref_dir, use_metal=False)
            self.assertTrue((ref_dir / "mac_reference.npz").exists())
            self.assertTrue((ref_dir / "mac_reference_meta.json").exists())

            rep = gate.verify_gate(ref_dir, backend="torch", out_report=Path(tmp) / "rep.json")
            self.assertTrue(rep["gate_pass"])
            self.assertFalse(rep["authorizes_study_use"])
            self.assertLessEqual(rep["max_rel_l2"]["forward_vs_cpu64"], 1e-4)
            self.assertLessEqual(rep["max_rel_l2"]["backproject_vs_cpu64"], 1e-4)
            self.assertLessEqual(rep["max_rel_l2"]["ground_vs_cpu64"], 1e-4)

            if pcx.cpp_cpu_available():
                rep_cpp = gate.verify_gate(ref_dir, backend="cpp", out_report=Path(tmp) / "rep_cpp.json")
                self.assertTrue(rep_cpp["gate_pass"])
                self.assertFalse(rep_cpp["authorizes_study_use"])

            # Perturb a reference array by > 1e-4 and confirm verify_gate aborts
            z = dict(np.load(ref_dir / "mac_reference.npz"))
            z["s0_fwd_ref"] = z["s0_fwd_ref"] * 1.01
            np.savez_compressed(ref_dir / "mac_reference.npz", **z)
            with self.assertRaises(SystemExit):
                gate.verify_gate(ref_dir, backend="torch")

    def test_runpod_setup_script_and_readme_exist_and_validate(self):
        import os
        import subprocess
        from pathlib import Path

        sh = Path("tools/runpod_setup.sh")
        self.assertTrue(sh.exists(), "tools/runpod_setup.sh missing")
        self.assertTrue(os.access(sh, os.X_OK), "tools/runpod_setup.sh must be executable")
        subprocess.run(["bash", "-n", str(sh)], check=True)
        txt = sh.read_text()
        for token in ("noise_ref.json", "partB.json", "physics_cuda_gate.py", "verify", "unittest"):
            self.assertIn(token, txt)

        readme = Path("README.md").read_text()
        self.assertIn("runpod_setup.sh", readme)
        self.assertIn("physics_cuda_gate.py", readme)


if __name__ == "__main__":
    unittest.main()
