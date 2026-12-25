import unittest
from tools.uclm_heldout_split import clusters, assign

class HeldoutSplitTests(unittest.TestCase):
    def test_pairs_are_merged_transitively(self):
        c=clusters(['a','b','c','d'],[('a','b'),('b','c')])
        self.assertEqual(sorted(map(sorted,c)),[['a','b','c'],['d']])

    def test_mixed_label_cluster_rejected(self):
        with self.assertRaisesRegex(ValueError,'mixed labels'):
            assign({'a':'1','b':'0'},[('a','b')],seed=1)

    def test_clusters_never_cross_splits_and_every_split_has_both_labels(self):
        labels={f'p{i}':'1' for i in range(20)}|{f'n{i}':'0' for i in range(20)}
        pairs=[('p0','p1'),('p1','p2'),('n0','n1')]
        s=assign(labels,pairs,seed=7)
        self.assertEqual(len({s['p0'],s['p1'],s['p2']}),1)
        self.assertEqual(s['n0'],s['n1'])
        for split in ('train','val','test'):
            self.assertEqual({labels[r] for r in s if s[r]==split},{'0','1'})

    def test_deterministic(self):
        labels={f'r{i}':str(i%2) for i in range(30)}
        self.assertEqual(assign(labels,[],seed=3),assign(labels,[],seed=3))

    def test_unknown_pair_member_rejected(self):
        with self.assertRaisesRegex(ValueError,'unknown'):assign({'a':'1'},[('a','zz')],seed=1)
