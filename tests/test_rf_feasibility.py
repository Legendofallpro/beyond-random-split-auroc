import math
import unittest
from tools.rf_feasibility import calculate

class RFTests(unittest.TestCase):
    def test_60ghz_4ghz_15m(self):
        r=calculate(60e9,4e9,15,.1,3)
        self.assertAlmostEqual(r['wavelength_m'],.004996540966666667)
        self.assertAlmostEqual(r['ideal_range_resolution_m'],.03747405725)
        self.assertAlmostEqual(r['object_angle_deg'],.381970448,places=7)
        self.assertAlmostEqual(r['aperture_scale_m'],.74948392,places=5)
        self.assertAlmostEqual(r['received_power_change_db'],-27.95880017)

    def test_scaling(self):
        a=calculate(60e9,4e9,5,.1,3);b=calculate(60e9,8e9,10,.1,3)
        self.assertAlmostEqual(b['ideal_range_resolution_m'],a['ideal_range_resolution_m']/2)
        self.assertAlmostEqual(b['received_power_change_db']-a['received_power_change_db'],-40*math.log10(2))
        self.assertAlmostEqual(b['aperture_scale_m']/a['aperture_scale_m'],2,places=3)

    def test_invalid_values(self):
        for i in range(5):
            for value in (0,-1,math.nan,math.inf):
                args=[60e9,4e9,15,.1,3];args[i]=value
                with self.subTest(i=i,value=value),self.assertRaises(ValueError):calculate(*args)
