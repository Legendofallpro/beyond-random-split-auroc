"""Audit declared matched states and split reuse, without loading any images.

This checks metadata conformance only. Hash equality cannot establish that a
renderer or instrument recorded the state claimed by its metadata. Required
state hashes must refer to actual serialized states/realized noise, not labels
or seeds alone. See physics/PASSIVE_COMPONENT_CONTROL_CONTRACT_2026-10-21.md.
"""
from collections import defaultdict
from collections.abc import Mapping
import re


STATE_HASH_FIELDS = (
    'body_state_sha256', 'pose_state_sha256', 'garment_state_sha256',
    'environment_state_sha256', 'sensor_state_sha256',
    'preprocessing_state_sha256', 'noise_realization_sha256',
)
IDENTITY_FIELDS = ('sample_id', 'pair_id', 'encounter_id',
                   'subject_group_id', 'session_group_id')
MATCH_FIELDS = ('split', 'encounter_id', 'subject_group_id', 'session_group_id') + STATE_HASH_FIELDS
SPLITS = frozenset(('fit', 'validation', 'test'))
VARIANTS = frozenset(('object_present', 'matched_empty'))


def audit_rows(rows):
    """Return errors for malformed pairs, changed states or group/noise reuse.

    Each pair is one object-present/empty counterfactual at one observation.
    Group identifiers are explicit provenance, not inferred personal identity.
    This is a strict prospective contract, not a retroactive Study 7 gate.
    """
    rows = list(rows)
    issues, valid = [], []
    pairs, sample_ids = defaultdict(list), set()

    def error(code, **context):
        issues.append({'code': code, **context})

    if not rows:
        error('empty_manifest')
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            error('invalid_row', row=index)
            continue
        bad = []
        for field in IDENTITY_FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or not value or value != value.strip():
                bad.append(field)
        for field in STATE_HASH_FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
                bad.append(field)
        if not isinstance(row.get('split'), str) or row['split'] not in SPLITS:
            bad.append('split')
        if not isinstance(row.get('variant'), str) or row['variant'] not in VARIANTS:
            bad.append('variant')
        if bad:
            error('missing_or_invalid_fields', row=index, fields=bad)
            continue
        if row['sample_id'] in sample_ids:
            error('duplicate_sample_id', row=index, sample_id=row['sample_id'])
        sample_ids.add(row['sample_id'])
        pairs[row['pair_id']].append(row)
        valid.append(row)

    for pair_id, members in pairs.items():
        if len(members) != 2 or {r['variant'] for r in members} != VARIANTS:
            error('invalid_pair_membership', pair_id=pair_id)
            continue
        left, right = members
        different = [field for field in MATCH_FIELDS if left[field] != right[field]]
        if different:
            error('matched_state_changed', pair_id=pair_id, fields=different)

    for field in ('encounter_id', 'subject_group_id', 'session_group_id',
                  'noise_realization_sha256'):
        by_value = defaultdict(set)
        for row in valid:
            by_value[row[field]].add(row['split'])
        for value, splits in by_value.items():
            if len(splits) > 1:
                error('cross_split_reuse', field=field, value=value, splits=sorted(splits))

    return {
        'schema': 'passive-matched-state-v1',
        'passed': not issues,
        'rows': len(rows),
        'schema_valid_rows': len(valid),
        'pairs': len(pairs),
        'issues': issues,
        'scope': 'Declared metadata conformance only; no image or physical validation.',
        'not_checked': [
            'Whether hashes actually represent the claimed recorded/rendered state',
            'Garment geometry, object-induced physical displacement or scene transfer',
            'Background/masked learner information, class balance or operating points',
            'Object-family/site holdout or nonidentical but correlated nuisance samples',
        ],
    }
