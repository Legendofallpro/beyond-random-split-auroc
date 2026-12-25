import unittest
import numpy as np
from tools.reproduce_metrics import episodes, confusion, rates

class ReproduceMetricTests(unittest.TestCase):
    def test_episodes_count_runs(self):
        self.assertEqual(episodes([0,1,1,0,1,0,0,1]),3)
        self.assertEqual(episodes([1,1,1]),1)
        self.assertEqual(episodes([]),0)

    def test_confusion_and_rates(self):
        c=confusion(np.array([1,1,0,0,0]),np.array([True,False,True,False,False]))
        self.assertEqual(c,dict(tp=1,fn=1,fp=1,tn=2))
        r=rates(c);self.assertEqual(r['sensitivity'],0.5);self.assertAlmostEqual(r['fpr'],1/3)

    def test_rates_without_negatives(self):
        self.assertIsNone(rates(dict(tp=2,fn=0,fp=0,tn=0))['fpr'])
