import unittest
import numpy as np
from tools.uclm_baseline import auroc, threshold_at_fpr, bootstrap_auroc

class BaselineMetricTests(unittest.TestCase):
    def test_auroc_perfect_random_and_ties(self):
        self.assertEqual(auroc(np.array([.1,.2,.8,.9]),np.array([0,0,1,1])),1.0)
        self.assertEqual(auroc(np.array([.5,.5]),np.array([0,1])),0.5)
        self.assertEqual(auroc(np.array([.9,.1]),np.array([0,1])),0.0)

    def test_auroc_single_class_is_nan(self):
        self.assertTrue(np.isnan(auroc(np.array([.1,.2]),np.array([1,1]))))

    def test_threshold_respects_fpr(self):
        s=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,.95]);y=np.array([0,0,0,0,0,1,0,1,1,1])
        t=threshold_at_fpr(s,y,0.2)
        self.assertLessEqual(((s>=t)&(y==0)).sum()/(y==0).sum(),0.2)
        self.assertEqual(t,0.6)

    def test_bootstrap_resamples_groups(self):
        s=np.array([.1,.9,.2,.8]);y=np.array([0,1,0,1]);g=np.array(['a','a','b','b'])
        lo,hi=bootstrap_auroc(s,y,g,n=200,seed=0)
        self.assertEqual((lo,hi),(1.0,1.0))
