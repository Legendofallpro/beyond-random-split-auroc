import unittest

import numpy as np
import torch

from tools import oviedo_benchmark as ob
from tools.uclm_baseline import auroc as ref_auroc


def fake_raw(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 162, 81), dtype=np.uint8)


class Decoding(unittest.TestCase):
    def test_offsets_and_halves(self):
        a = np.zeros((162, 81), np.uint8)
        a[:81] = 130   # real part -> +2
        a[81:] = 100   # imaginary part -> -22
        re, im = ob.decode_png(a)
        self.assertEqual(re.shape, (81, 81))
        self.assertTrue(np.all(re == 2) and np.all(im == -22))
        a[0, 0], a[81, 0] = 128, 122   # exactly the offsets decode to zero
        re, im = ob.decode_png(a)
        self.assertEqual((re[0, 0], im[0, 0]), (0, 0))

    def test_torch_input_matches_numpy_decoding(self):
        raw = fake_raw(3)
        x = ob.to_input(torch.from_numpy(raw), "complex").numpy()
        for i in range(3):
            re, im = ob.decode_png(raw[i])
            np.testing.assert_array_equal(x[i, 0], re)
            np.testing.assert_array_equal(x[i, 1], im)

    def test_magnitude(self):
        a = np.zeros((162, 81), np.uint8)
        a[:81] = 128 + 3
        a[81:] = 122 - 4
        m = ob.to_input(torch.from_numpy(a[None]), "magnitude")
        self.assertEqual(tuple(m.shape), (1, 1, 81, 81))
        np.testing.assert_allclose(m.numpy(), 5.0, rtol=1e-6)
        raw = fake_raw(4, 1)
        c = ob.to_input(torch.from_numpy(raw), "complex")
        np.testing.assert_allclose(ob.to_input(torch.from_numpy(raw), "magnitude")[:, 0],
                                   torch.sqrt(c[:, 0] ** 2 + c[:, 1] ** 2), rtol=1e-6)


class Controls(unittest.TestCase):
    def test_standardize_per_image_per_channel(self):
        x = ob.to_input(torch.from_numpy(fake_raw(5, 2)), "complex") * 3 + 7
        z = ob.standardize(x)
        np.testing.assert_allclose(z.mean(dim=(2, 3)).numpy(), 0.0, atol=1e-4)
        np.testing.assert_allclose(z.std(dim=(2, 3), unbiased=False).numpy(), 1.0, atol=1e-4)
        zm = ob.standardize(ob.to_input(torch.from_numpy(fake_raw(5, 3)), "magnitude"))
        np.testing.assert_allclose(zm.mean(dim=(2, 3)).numpy(), 0.0, atol=1e-4)
        np.testing.assert_allclose(zm.std(dim=(2, 3), unbiased=False).numpy(), 1.0, atol=1e-4)

    def test_shuffle_preserves_sorted_values_and_same_perm_for_channels(self):
        x = ob.to_input(torch.from_numpy(fake_raw(6, 4)), "complex")
        g = torch.Generator().manual_seed(0)
        perms = ob.make_perms(6, g)
        for p in perms:
            self.assertEqual(sorted(p.tolist()), list(range(81 * 81)))
        y = ob.shuffle_pixels(x, perms)
        self.assertEqual(y.shape, x.shape)
        for i in range(6):
            for c in range(2):
                np.testing.assert_array_equal(np.sort(y[i, c].flatten().numpy()), np.sort(x[i, c].flatten().numpy()))
            # identical permutation on both channels: y[i, c].flat[j] == x[i, c].flat[perms[i, j]]
            for c in range(2):
                np.testing.assert_array_equal(y[i, c].flatten().numpy(), x[i, c].flatten().numpy()[perms[i].numpy()])
        self.assertFalse(torch.equal(y, x))
        # different images get different permutations
        self.assertFalse(torch.equal(perms[0], perms[1]))

    def test_fixed_eval_permutations_repeat(self):
        a = ob.make_perms(8, torch.Generator().manual_seed(ob.SEED0))
        b = ob.make_perms(8, torch.Generator().manual_seed(ob.SEED0))
        self.assertTrue(torch.equal(a, b))


class Folds(unittest.TestCase):
    def test_block_of_case(self):
        self.assertEqual(ob.block_of_case(np.array([1, 50, 51, 100, 101, 250])).tolist(), [0, 0, 1, 1, 2, 4])

    def test_fold_assignment(self):
        for k in range(5):
            tb, vb, trb = ob.fold_blocks(k)
            self.assertEqual(tb, k)
            self.assertEqual(vb, (k + 1) % 5)
            self.assertEqual(len(trb), 3)
            self.assertEqual(sorted([tb, vb] + trb), [0, 1, 2, 3, 4])
        self.assertEqual(ob.fold_blocks(4)[1], 0)

    def test_fold_indices_disjoint(self):
        meta = {"u_block": np.repeat(np.arange(5), 4)}
        tr, va, te = ob.fold_indices(meta, 3)
        self.assertEqual(set(meta["u_block"][te]), {3})
        self.assertEqual(set(meta["u_block"][va]), {4})
        self.assertEqual(set(meta["u_block"][tr]), {0, 1, 2})

    def test_recording_ids(self):
        cls = np.repeat(np.arange(6), 5)
        blk = np.tile(np.arange(5), 6)
        rid = ob.recording_id(cls, blk)
        self.assertEqual(sorted(rid.tolist()), list(range(30)))
        self.assertEqual(len(set(rid.tolist())), 30)
        self.assertEqual(ob.recording_name(int(ob.recording_id(2, 3))), "Gun|block3")

    def test_class_order_and_threats(self):
        self.assertEqual(sorted(ob.CLASSES), list(ob.CLASSES))
        self.assertEqual({ob.CLASSES[i] for i in ob.THREAT}, {"Gun", "Metal_Knife", "Ceramic_Knife", "Synthetic_Bomb"})
        self.assertEqual(len(ob.TASKS["T3"][0]), 5)


class Metrics(unittest.TestCase):
    def test_auroc_matches_reference_with_ties(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            s = np.round(rng.normal(size=300), 1)
            y = rng.random(300) < 0.4
            self.assertAlmostEqual(ob.auroc(s, y), ref_auroc(s, y), places=12)
        self.assertTrue(np.isnan(ob.auroc([1, 2], [1, 1])))

    def test_threshold_at_sensitivity(self):
        y = np.array([1] * 10 + [0] * 10)
        s = np.concatenate([np.arange(1, 11) / 10.0, np.zeros(10)])
        t = ob.threshold_at_sensitivity(s, y)
        self.assertGreaterEqual((s[y == 1] >= t).mean(), 0.9)
        self.assertLess((s[y == 1] >= t + 1e-9).mean(), 0.9)

    def test_majority_vote_uses_duplicates(self):
        # one test window (class 2, case 1) with 5 frames mapped to unique frames [0, 0, 0, 1, 2]
        all_class = np.array([2] * 5)
        all_case = np.array([1] * 5)
        all_uidx = np.array([0, 0, 0, 1, 2])
        pred = np.array([2, 5, 5])  # duplicates of unique 0 outvote
        acc, n = ob.majority_vote_accuracy(pred, all_class, all_case, all_uidx, 0)
        self.assertEqual((acc, n), (1.0, 1))   # votes: class 2 x3 (unique 0 thrice) vs 5 x2
        pred = np.array([5, 2, 2])
        acc, n = ob.majority_vote_accuracy(pred, all_class, all_case, all_uidx, 0)
        self.assertEqual(acc, 0.0)

    def test_m0_features_shape_and_percentiles(self):
        raw = fake_raw(3, 5)
        f = ob.m0_features(raw)
        self.assertEqual(f.shape, (3, 72))
        re, im = ob.decode_png(raw[0])
        np.testing.assert_allclose(f[0, 0], re.std(), rtol=1e-4)
        np.testing.assert_allclose(f[0, 1:8], np.percentile(re, ob.PCTS), rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(f[0, 8:24].sum(), 1.0, rtol=1e-5)
        np.testing.assert_allclose(f[0, 24:48].shape, (24,))
        mag = np.sqrt(re ** 2 + im ** 2)
        np.testing.assert_allclose(f[0, 48], mag.std(), rtol=1e-4)

    def test_m0_fit_separable(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 6, 600)
        X = rng.normal(size=(600, 5)).astype(np.float32)
        X[:, 0] += y * 3
        (p,) = ob.fit_m0(X, y, [X])
        self.assertGreater((p.argmax(1) == y).mean(), 0.7)
        np.testing.assert_allclose(p.sum(1), 1.0, rtol=1e-5)


class Net(unittest.TestCase):
    def test_forward_shapes(self):
        for ch in (1, 2):
            net = ob.build_net(ch)
            out = net(torch.zeros(2, ch, 81, 81))
            self.assertEqual(tuple(out.shape), (2, 6))
            convs = [m for m in net if isinstance(m, torch.nn.Conv2d)]
            self.assertEqual([c.out_channels for c in convs], [32, 32, 64, 64])


if __name__ == "__main__":
    unittest.main()
