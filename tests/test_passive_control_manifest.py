"""Small metadata fixtures only, not a simulated dataset or training run."""
import hashlib
import unittest

from tools import passive_control_manifest as contract


def pair(tag='a', split='fit'):
    state = {field: hashlib.sha256(f'{field}:{tag}'.encode()).hexdigest()
             for field in contract.STATE_HASH_FIELDS}
    shared = dict(pair_id=f'pair:{tag}', encounter_id=f'encounter:{tag}',
                  subject_group_id=f'subject:{tag}', session_group_id=f'session:{tag}',
                  split=split, **state)
    return [dict(shared, sample_id=f'present:{tag}', variant='object_present'),
            dict(shared, sample_id=f'empty:{tag}', variant='matched_empty')]


class DeclaredStateAudit(unittest.TestCase):
    def codes(self, rows):
        return [x['code'] for x in contract.audit_rows(rows)['issues']]

    def test_valid_pairs_and_disjoint_splits(self):
        result = contract.audit_rows(pair('a') + pair('b', 'validation') + pair('c', 'test'))
        self.assertTrue(result['passed'])
        self.assertEqual((result['rows'], result['pairs']), (6, 3))

    def test_localized_coat_change_is_rejected(self):
        rows = pair()
        rows[1]['garment_state_sha256'] = hashlib.sha256(b'coat removed with object').hexdigest()
        result = contract.audit_rows(rows)
        self.assertFalse(result['passed'])
        self.assertIn('garment_state_sha256', result['issues'][0]['fields'])

    def test_every_declared_pair_state_must_match(self):
        for field in contract.STATE_HASH_FIELDS:
            with self.subTest(field=field):
                rows = pair()
                rows[1][field] = 'f'*64
                self.assertIn('matched_state_changed', self.codes(rows))

    def test_repeated_looks_stay_in_one_split(self):
        rows = pair('a') + pair('b', 'test')
        for row in rows[2:]:
            row['encounter_id'] = rows[0]['encounter_id']
        self.assertIn('cross_split_reuse', self.codes(rows))

    def test_subject_session_and_realized_noise_reuse_rejected(self):
        for field in ('subject_group_id', 'session_group_id', 'noise_realization_sha256'):
            with self.subTest(field=field):
                rows = pair('a') + pair('b', 'validation')
                for row in rows[2:]:
                    row[field] = rows[0][field]
                result = contract.audit_rows(rows)
                self.assertTrue(any(x['code'] == 'cross_split_reuse' and x['field'] == field
                                    for x in result['issues']))

    def test_paired_noise_reuse_is_intentional(self):
        self.assertTrue(contract.audit_rows(pair())['passed'])

    def test_missing_pair_member_or_duplicate_variant_rejected(self):
        self.assertIn('invalid_pair_membership', self.codes(pair()[:1]))
        rows = pair()
        rows[1]['variant'] = 'object_present'
        self.assertIn('invalid_pair_membership', self.codes(rows))

    def test_missing_unknown_and_malformed_metadata_rejected(self):
        for field, value in [('subject_group_id', ''), ('split', 'unknown'),
                             ('noise_realization_sha256', 'seed:64'),
                             ('sample_id', ' a'), ('pair_id', True),
                             ('variant', []), ('split', {})]:
            with self.subTest(field=field):
                rows = pair()
                rows[0][field] = value
                self.assertIn('missing_or_invalid_fields', self.codes(rows))

    def test_duplicate_sample_id_rejected(self):
        rows = pair()
        rows[1]['sample_id'] = rows[0]['sample_id']
        self.assertIn('duplicate_sample_id', self.codes(rows))

    def test_pair_cannot_cross_splits(self):
        rows = pair()
        rows[1]['split'] = 'test'
        self.assertIn('matched_state_changed', self.codes(rows))

    def test_empty_or_nonmapping_row_rejected(self):
        self.assertIn('empty_manifest', self.codes([]))
        self.assertIn('invalid_row', self.codes([None]))


if __name__ == '__main__':
    unittest.main()
