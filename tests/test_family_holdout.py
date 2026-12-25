import unittest
from tools.uclm_family_holdout import family, fold_split, gun_position

R=lambda c,f,t:f'X/{c}/L1_I1_{f}_{t}'
class FamilyHoldoutTests(unittest.TestCase):
    def test_family_and_gun_position_tokens(self):
        self.assertEqual(family('X/Handgun/L1_I1_NM_C_AP_TX_PC_3'),'NM_C')
        self.assertEqual(gun_position('X/Handgun/L1_I1_NM_C_AP_TX_PC_3'),'AP')
        self.assertEqual(gun_position('X/No_Gun/L1_I1_NM_C_O1_BAP_TX_PL_1'),'none')

    def test_heldout_family_only_in_test_and_both_labels_in_val(self):
        labels={}
        for fam in ('M_NC','NM_C','NM_NC'):
            for i in range(6):labels[R('Handgun',fam,f'BDP_T0_PC_{i}')]='1';labels[R('No_Gun',fam,f'O_PC_{i}')]='0'
        s=fold_split(labels,[],'NM_C')
        self.assertTrue(all((s[r]=='test')==(family(r)=='NM_C') for r in labels))
        self.assertEqual({labels[r] for r in labels if s[r]=='val'},{'0','1'})

    def test_pair_crossing_families_rejected(self):
        labels={R('Handgun','M_NC','BDP_PC_1'):'1',R('Handgun','NM_C','BDP_PC_1'):'1'}
        with self.assertRaisesRegex(ValueError,'crosses'):fold_split(labels,[tuple(labels)],'M_NC')
