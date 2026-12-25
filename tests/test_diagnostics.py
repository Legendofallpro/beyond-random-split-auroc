import unittest
import numpy as np
from tools.uclm_diagnostics import box_mask, control_box, expand, masked

class DiagnosticHelperTests(unittest.TestCase):
    def test_box_mask_clips_and_covers(self):
        m=box_mask([[-5,-5,10,10]],shape=(20,20))
        self.assertTrue(m[0:5,0:5].all());self.assertEqual(m.sum(),25)

    def test_expand_keeps_centre(self):
        self.assertEqual(expand([10,10,10,10],0.2),[9.0,9.0,12.0,12.0])

    def test_control_box_inside_person_and_disjoint(self):
        rng=np.random.default_rng(0);g=[10,10,5,5];p=[0,0,40,40]
        c=control_box(g,p,rng)
        self.assertTrue(0<=c[0] and c[0]+5<=40 and 0<=c[1] and c[1]+5<=40)
        self.assertTrue(c[0]+5<=10 or 15<=c[0] or c[1]+5<=10 or 15<=c[1])
        self.assertIsNone(control_box([0,0,50,50],p,rng))

    def test_masked_fill_and_keep(self):
        x=np.ones((4,4,3),np.float32);m=np.zeros((4,4),bool);m[0,0]=True
        self.assertEqual(masked(x,fill=m)[0,0].sum(),0);self.assertEqual(masked(x,keep=m).sum(),3)
