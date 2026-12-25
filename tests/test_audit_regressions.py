"""Synthetic software regression tests; no detector-performance measurements."""
import math
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from tools.group_split import assign
from tools.event_metrics import evaluate, select_threshold
from tools.screening_eval import audit_and_evaluate
from tools.continuous_alerts import rate
from tools.dataset_audit import inventory_zip
from tools.uclm_manifest import from_zip


def events():
    return [dict(encounter_id=str(i), mode='portable_targeted', split=s,
                 label=l, score=x, subject_id=p)
            for i,(s,l,x,p) in enumerate([
                ('val','0','.1','a'),('val','1','.9','b'),
                ('test','0','.2','c'),('test','1','.8','d')])]


class RegressionTests(unittest.TestCase):
    def test_partial_ids_still_reject_known_overlap(self):
        rows=events(); rows[1]['subject_id']=''; rows[3]['subject_id']='a'
        with self.assertRaisesRegex(ValueError,'subject_id overlaps'):
            audit_and_evaluate(rows)

    def test_whitespace_overlap_rejected(self):
        rows=events(); rows[3]['subject_id']=' a '
        with self.assertRaisesRegex(ValueError,'subject_id overlaps'):
            audit_and_evaluate(rows)

    def test_empty_group_columns_rejected(self):
        rows=[dict(row_id=str(i),label='0') for i in range(4)]
        with self.assertRaisesRegex(ValueError,'group'):
            assign(rows,[])

    def test_group_columns_are_unique_and_nonblank(self):
        rows=[dict(row_id=str(i),label='0',subject=str(i)) for i in range(4)]
        for cols in (['subject','subject'], ['subject',' subject '], [''], [' ']):
            with self.subTest(cols=cols), self.assertRaisesRegex(ValueError,'group'):
                assign(rows,cols)

    def test_nonfinite_and_wrong_length_ratios_rejected(self):
        rows=[dict(row_id=str(i),label='0',subject=str(i)) for i in range(4)]
        for ratios in ((math.nan,.2,.3),(math.inf,.2,.3),(.5,.5),(.4,.3,.2,.1),(.6,.2,.1),(.8,.2,0)):
            with self.subTest(ratios=ratios), self.assertRaises(ValueError):
                assign(rows,['subject'],ratios=ratios)

    def test_missing_row_id_is_value_error(self):
        with self.assertRaisesRegex(ValueError,'missing row_id'):
            assign([dict(label='1',subject='a')],['subject'])

    def test_normalized_row_duplicates_rejected(self):
        rows=[dict(row_id=i,label='0',subject=i) for i in ('a',' a ','b','c')]
        with self.assertRaisesRegex(ValueError,'unique'):
            assign(rows,['subject'])

    def test_invalid_fpr_api_rejected(self):
        rows=[dict(event_id=r['encounter_id'],split=r['split'],label=r['label'],score=r['score']) for r in events()]
        for fpr in (-.1,2,math.nan,math.inf,-math.inf):
            with self.subTest(fpr=fpr),self.assertRaisesRegex(ValueError,'fpr'):
                evaluate(rows,fpr)
            with self.subTest(selector_fpr=fpr),self.assertRaisesRegex(ValueError,'fpr'):
                select_threshold([r for r in rows if r['split']=='val'],fpr)

    def test_partial_ids_without_overlap_remain_unknown(self):
        rows=events(); rows[1]['subject_id']=''
        result=audit_and_evaluate(rows)['modes']['portable_targeted']
        self.assertIn('subject_id',result['disjointness_unknown'])
        self.assertNotIn('subject_id',result['disjointness_checked'])

    def test_group_cli_rejects_existing_split_and_duplicate_headers(self):
        tool=Path(__file__).resolve().parents[1]/'tools/group_split.py'
        for header in ('row_id,label,subject,split','row_id,label,subject,subject'):
            with self.subTest(header=header),tempfile.TemporaryDirectory() as td:
                src=Path(td)/'manifest.csv';out=Path(td)/'split.csv'
                src.write_text(header+'\na,0,a,old\nb,1,b,old\nc,0,c,old\n',encoding='utf-8')
                result=subprocess.run([sys.executable,str(tool),str(src),'--group-cols','subject','--output',str(out)],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertRegex(result.stderr,'split column|duplicate column')
                self.assertFalse(out.exists())

    def test_same_monitoring_time_cannot_cross_splits(self):
        windows=[dict(window_id=str(i),site_id='site1',split=s,start_s='0',end_s='100',label='0')
                 for i,s in enumerate(('val','test'))]
        with self.assertRaisesRegex(ValueError,'overlapping'):
            rate(windows,[])

    def test_unsafe_zip_names_rejected_before_read(self):
        for name in ('../outside.mp4','/absolute.mp4','a\\b.mp4','C:/outside.mp4'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as td:
                p=Path(td)/'bad.zip'
                with zipfile.ZipFile(p,'w') as z:z.writestr(name,b'x')
                with self.assertRaises(ValueError):inventory_zip(p)
                with self.assertRaises(ValueError):from_zip(p)

    def test_duplicate_zip_member_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bad.zip'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with zipfile.ZipFile(p,'w') as z:
                    z.writestr('Handgun/s/video.mp4',b'x')
                    z.writestr('Handgun/s/video.mp4',b'y')
            with self.assertRaisesRegex(ValueError,'duplicate'):inventory_zip(p)
            with self.assertRaisesRegex(ValueError,'duplicate'):from_zip(p)

    def test_symlink_zip_member_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bad.zip'; info=zipfile.ZipInfo('link.mp4')
            info.create_system=3;info.external_attr=(0o120777<<16)
            with zipfile.ZipFile(p,'w') as z:z.writestr(info,'../target')
            with self.assertRaisesRegex(ValueError,'symlink'):inventory_zip(p)
