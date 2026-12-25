import unittest
from tools.uclm_split_gate import assess

class SplitGateTests(unittest.TestCase):
    def test_missing_ids_block_real_assignments(self):
        rows=[dict(row_id='r',recording_id='r',label='1',subject_id='',session_id='')]
        r=assess(rows,{'required_group_columns':['subject_id','session_id','recording_id']})
        self.assertEqual(r['status'],'blocked')
        self.assertEqual(r['missing_group_rows']['subject_id'],1)
        self.assertEqual(r['frozen_assignments'],0)

    def test_reported_single_cohort_cannot_be_split_by_filename(self):
        rows=[dict(row_id=str(i),label=str(i%2),subject_id=str(i)) for i in range(6)]
        r=assess(rows,{'required_group_columns':['subject_id'],'reported_single_cohort':True})
        self.assertEqual(r['reported_cohort_components'],1)
        self.assertEqual(r['status'],'blocked')
        self.assertIn('Only 1 independent',r['reported_cohort_splitter_rejection'])

    def test_metadata_completeness_does_not_freeze_without_review(self):
        rows=[dict(row_id=str(i),label=str(i%2),subject_id=str(i)) for i in range(6)]
        r=assess(rows,{'required_group_columns':['subject_id']})
        self.assertEqual(r['status'],'requires_manual_protocol_and_duplicate_review')
        self.assertEqual(r['frozen_assignments'],0)

    def test_empty_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError,'empty'):assess([],{'required_group_columns':['subject_id']})
