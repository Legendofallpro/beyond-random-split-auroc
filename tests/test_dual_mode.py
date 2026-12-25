import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from tools.fetch_uclm import verify, PUBLISHED_MD5
from tools.uclm_manifest import from_zip, report
from tools.screening_eval import audit_and_evaluate


def sample(mode, prefix):
    vals=[('val','1',.81),('val','1',.71),('val','0',.2),('val','0',.45),
          ('test','1',.8),('test','1',.55),('test','0',.33),('test','0',.12)]
    return [{'encounter_id':f'{prefix}_{i}', 'mode':mode,'split':split,'label':label,
             'score':str(score),'subject_id':f'{prefix}_s{i}',
             'session_id':f'{prefix}_sess{i}', 'source_video_id':f'{prefix}_v{i}'}
            for i,(split,label,score) in enumerate(vals)]

class DualModeTests(unittest.TestCase):
    def test_disjoint_multiple_modes(self):
        a=sample('portable_targeted','P')
        b=sample('fixed_walkthrough','W')
        c=sample('fixed_standoff','F')
        ret=audit_and_evaluate(a+b+c,.0)
        self.assertEqual(len(ret['modes']),3)
        self.assertIn('test',ret['modes']['fixed_walkthrough'])
        self.assertIn('session_id',ret['modes']['portable_targeted']['disjointness_checked'])
        json.dumps(ret)

    def test_repeated_subject_between_val_and_test_rejected(self):
        a=sample('portable_targeted','P')
        a[-1]['subject_id']=a[0]['subject_id']
        with self.assertRaisesRegex(ValueError,'subject_id overlaps'):
            audit_and_evaluate(a)

    def test_missing_id_reported_not_guessed(self):
        a=sample('fixed_walkthrough','W')
        for row in a: row.pop('subject_id')
        ret=audit_and_evaluate(a)
        self.assertIn('subject_id',ret['modes']['fixed_walkthrough']['disjointness_unknown'])

    def test_same_label_validation_rejected(self):
        a=sample('portable_targeted','P')
        a=[row for row in a if not (row['split']=='val' and row['label']=='1')]
        with self.assertRaisesRegex(ValueError,'requires both'):
            audit_and_evaluate(a)

    def test_nan_rejected(self):
        a=sample('portable_targeted','P')
        a[0]['score']='NaN'
        with self.assertRaisesRegex(ValueError,'finite'):
            audit_and_evaluate(a)

    def test_uclm_recording_manifest_preserves_unknown_subject(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'dataset.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('UCLM_Thermal_Imaging_Dataset/Handgun/scene1/video.mp4',b'x')
                z.writestr('UCLM_Thermal_Imaging_Dataset/Handgun/scene1/label.json',json.dumps({'frames':[1]}))
                z.writestr('UCLM_Thermal_Imaging_Dataset/No_Gun/scene2/video.mp4',b'y')
                z.writestr('UCLM_Thermal_Imaging_Dataset/No_Gun/scene2/label.json',json.dumps({'frames':[]}))
            rows=from_zip(p)
            self.assertEqual(len(rows),2)
            self.assertEqual({r['published_label'] for r in rows},{0,1})
            self.assertTrue(all(r['subject_id']=='' for r in rows))
            self.assertEqual(report(rows)['recordings'],2)

    def test_download_checksum_failure_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fake.zip'
            with zipfile.ZipFile(path,'w') as z:z.writestr('x',b'1')
            with self.assertRaisesRegex(ValueError,'Publisher MD5 mismatch'):
                verify(path)

if __name__=='__main__': unittest.main()
