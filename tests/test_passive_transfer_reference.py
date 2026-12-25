"""Deterministic algebra only: no Study 7 scene/learner execution."""
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import unittest

from tools import passive_transfer_reference as ref


class LayerContract(unittest.TestCase):
    def test_conditional_reflection_has_explicit_absolute_coefficients(self):
        layer = ref.PowerLayer.from_conditional_reflection(0.5, 0.01)
        self.assertEqual(layer, ref.PowerLayer(0.5, 0.005, 0.495))
        self.assertEqual(ref.PowerLayer.from_conditional_reflection(1, 0.8),
                         ref.PowerLayer(1, 0, 0))

    def test_invalid_coefficients_rejected(self):
        for values in [(-0.1, 0.1, 1), (0.5, 0.1, 0.5),
                       (float('nan'), 0, 1), (float('inf'), 0, 0),
                       (True, 0, 0), ('0.5', 0, 0.5), (1, 1e-14, 0),
                       (0, 1-1e-16, 0)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                ref.PowerLayer(*values)
        for bad in (-0.1, 1.1, True, float('nan')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ref.PowerLayer.from_conditional_reflection(0.5, bad)


class TwoPathLimits(unittest.TestCase):
    def result(self, a=0.5, b=0.5, r=1.0, p=300.0, f=301.0, e=280.0):
        return ref.nonreflecting_two_path(
            transmission_in=a, transmission_out=b, reflectance=r,
            object_brightness_k=p, cloth_brightness_k=f,
            environment_brightness_k=e)

    def test_cold_warm_reference_values(self):
        for env, expected in [(58, 240.25), (280, 295.75), (295, 299.5)]:
            with self.subTest(env=env):
                self.assertAlmostEqual(self.result(e=env).exterior_k, expected,
                                       delta=1e-9)
        skin = self.result(r=0.615, p=307)
        self.assertAlmostEqual(skin.exterior_k - self.result().exterior_k,
                               3.17625, delta=1e-9)

    def test_uncovered_and_opaque_outgoing_limits(self):
        self.assertAlmostEqual(self.result(a=1, b=1, r=0.25).exterior_k, 295,
                               delta=1e-9)
        self.assertEqual(self.result(b=0).exterior_k, 301)

    def test_black_object_independent_of_incoming_path(self):
        for a in (0, 0.3, 1):
            self.assertEqual(self.result(a=a, r=0, p=307).exterior_k, 304)

    def test_unequal_paths_against_exact_rational_arithmetic(self):
        a, b, r = Fraction(1, 3), Fraction(3, 5), Fraction(7, 10)
        p, f, e = map(Fraction, (307, 301, 58))
        incident = a * e + (1 - a) * f
        leaving = (1 - r) * p + r * incident
        expected = b * leaving + (1 - b) * f
        got = self.result(float(a), float(b), float(r), float(p), float(f), float(e))
        self.assertAlmostEqual(got.exterior_k, float(expected), delta=1e-9)

    def test_isothermal_identity(self):
        for a, b, r in [(0, 1, 1), (1, 0, 0.5), (0.2, 0.8, 0.615)]:
            self.assertAlmostEqual(self.result(a, b, r, 295, 295, 295).exterior_k,
                                   295, delta=1e-9)

    def test_invalid_surface_and_path_inputs(self):
        for kwargs in [dict(a=-0.1), dict(b=1.1), dict(r=float('nan')),
                       dict(p=-1), dict(f=True), dict(e=float('inf'))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.result(**kwargs)


class PlanarCavityLimits(unittest.TestCase):
    def result(self, layer, r=0.615, p=307, f=301, e=58):
        return ref.planar_cavity(layer=layer, reflectance=r,
                                 object_brightness_k=p, cloth_brightness_k=f,
                                 environment_brightness_k=e)

    def test_transparent_cloth(self):
        self.assertAlmostEqual(self.result(ref.PowerLayer(1, 0, 0)).exterior_k,
                               153.865, delta=1e-9)

    def test_opaque_cloth_hides_object(self):
        layer = ref.PowerLayer(0, 0.2, 0.8)
        for r, p in [(0, 307), (0.9, 280), (1, 300)]:
            self.assertAlmostEqual(self.result(layer, r, p).exterior_k,
                                   252.4, delta=1e-9)

    def test_black_object(self):
        layer = ref.PowerLayer(0.4, 0.1, 0.5)
        self.assertAlmostEqual(self.result(layer, r=0).exterior_k,
                               279.1, delta=1e-9)

    def test_nonreflecting_cavity_recovers_two_path(self):
        for tau, r in [(0, 1), (1, 0.5), (0.5, 1), (0.3, 0.615)]:
            got = self.result(ref.PowerLayer(tau, 0, 1-tau), r)
            expected = ref.nonreflecting_two_path(
                transmission_in=tau, transmission_out=tau, reflectance=r,
                object_brightness_k=307, cloth_brightness_k=301,
                environment_brightness_k=58)
            self.assertAlmostEqual(got.exterior_k, expected.exterior_k, delta=1e-9)

    def test_cavity_against_independent_bounce_sum(self):
        tau, rho, alpha, r = 0.2, 0.6, 0.2, 0.8
        # Successively add physical bounce contributions, with explicit tail.
        launch = (1-r)*307 + r*tau*58 + r*alpha*301
        gain = r*rho
        leaving, contribution = 0.0, launch
        for _ in range(100):
            leaving += contribution
            contribution *= gain
        self.assertLess(contribution / (1-gain), 1e-10)
        expected = tau*leaving + alpha*301 + rho*58
        got = self.result(ref.PowerLayer(tau, rho, alpha), r)
        self.assertAlmostEqual(got.exterior_k, expected, delta=1e-9)
        self.assertAlmostEqual(got.object_incident_k,
                               tau*58 + alpha*301 + rho*got.object_leaving_k,
                               delta=1e-9)

    def test_weights_convexity_and_isothermal(self):
        layers = [ref.PowerLayer(1, 0, 0), ref.PowerLayer(0, 0, 1),
                  ref.PowerLayer(0.2, 0.6, 0.2), ref.PowerLayer(0, 1, 0)]
        for layer in layers:
            for r in (0, 0.615, 1):
                with self.subTest(layer=layer, r=r):
                    w = ref.planar_cavity_weights(layer=layer, reflectance=r)
                    weights = (w.object, w.environment, w.cloth)
                    self.assertTrue(all(x >= 0 for x in weights))
                    self.assertAlmostEqual(math.fsum(weights), 1, delta=1e-10)
                    got = self.result(layer, r)
                    self.assertGreaterEqual(got.exterior_k, 58-1e-9)
                    self.assertLessEqual(got.exterior_k, 307+1e-9)
                    self.assertAlmostEqual(got.exterior_k,
                                           w.object*307+w.environment*58+w.cloth*301,
                                           delta=1e-9)
                    self.assertAlmostEqual(self.result(layer, r, 295, 295, 295).exterior_k,
                                           295, delta=1e-9)

    def test_singular_internal_state_is_explicit(self):
        got = self.result(ref.PowerLayer(0, 1, 0), r=1)
        self.assertFalse(got.internal_state_defined)
        self.assertIsNone(got.object_incident_k)
        self.assertIsNone(got.object_leaving_k)
        self.assertEqual(got.exterior_k, 58)

    def test_near_singular_case_is_not_clamped(self):
        layer = ref.PowerLayer(1e-8, 1-1e-8, 0)
        got = self.result(layer, r=1)
        self.assertTrue(got.internal_state_defined)
        self.assertAlmostEqual(got.exterior_k, 58, delta=1e-9)

    def test_near_singular_internal_isothermal_identity(self):
        for layer in (ref.PowerLayer(1e-12, 1-1e-12, 0),
                      ref.PowerLayer(1e-12, 1-1e-16, 0)):
            with self.subTest(layer=layer):
                got = self.result(layer, r=1, p=295, f=295, e=295)
                self.assertAlmostEqual(got.object_leaving_k, 295, delta=1e-9)
                self.assertAlmostEqual(got.object_incident_k, 295, delta=1e-9)
                self.assertAlmostEqual(got.exterior_k, 295, delta=1e-9)
                w = ref.planar_cavity_weights(layer=layer, reflectance=1)
                self.assertAlmostEqual(w.object+w.environment+w.cloth, 1, delta=1e-10)

    def test_near_singular_rational_source_weights(self):
        # R=1 makes internal weights exactly tau/(tau+alpha), alpha/(tau+alpha).
        layer = ref.PowerLayer(1e-12, 1-3e-12, 2e-12)
        got = self.result(layer, r=1)
        expected = float(Fraction(58, 3) + Fraction(2*301, 3))
        self.assertAlmostEqual(got.object_leaving_k, expected, delta=1e-9)

    def test_invalid_cavity_arguments(self):
        for layer, r, p in [(None, 1, 300), (ref.PowerLayer(0, 0, 1), 1.1, 300),
                            (ref.PowerLayer(1, 0, 0), 0, float('nan'))]:
            with self.subTest(layer=layer, r=r), self.assertRaises(ValueError):
                self.result(layer, r=r, p=p)


class BrightnessUnits(unittest.TestCase):
    def test_planck_conversion_against_high_precision(self):
        with localcontext() as context:
            context.prec = 60
            h, k = Decimal('6.62607015e-34'), Decimal('1.380649e-23')
            for f in (94_000_000_000, 250_000_000_000):
                for t in (2.7, 58, 280, 295, 307):
                    theta = h * Decimal(f) / k
                    expected = theta / ((theta/Decimal(str(t))).exp()-1)
                    got = ref.physical_to_rj_k(t, f)
                    self.assertAlmostEqual(got, float(expected), delta=1e-9)
                    self.assertAlmostEqual(ref.rj_to_physical_k(got, f), t, delta=1e-9)
                    self.assertLess(got, t)

    def test_zero_and_cold_limits(self):
        self.assertEqual(ref.physical_to_rj_k(0, 94e9), 0)
        self.assertEqual(ref.rj_to_physical_k(0, 94e9), 0)
        self.assertEqual(ref.physical_to_rj_k(1e-9, 250e9), 0)

    def test_invalid_units_rejected(self):
        for function in (ref.physical_to_rj_k, ref.rj_to_physical_k):
            for t, f in [(-1, 94e9), (295, 0), (295, float('inf')),
                         (True, 94e9), (295, '94e9')]:
                with self.subTest(function=function.__name__, t=t, f=f), self.assertRaises(ValueError):
                    function(t, f)


if __name__ == '__main__':
    unittest.main()
