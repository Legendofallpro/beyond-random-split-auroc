import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from tools.dataset_audit import inventory_zip, inventory_directory
from tools.group_split import assign
from tools.event_metrics import evaluate

class AuditToolTests(unittest.TestCase):
    def test_zip_inventories_and_inspects_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'mini.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('Handgun/session_1/video.mp4',b'not a real video')
                z.writestr('Handgun/session_1/label.json',json.dumps({'annotations':[]}))
                z.writestr('NoGun/session_2/video.mp4',b'not a real video')
            rows,corrupt=inventory_zip(p)
            self.assertFalse(corrupt)
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['top_level_keys'],'annotations')
            self.assertEqual(rows[1]['annotations_found'],0)

    def test_directory_without_ffprobe_failure(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'s1';folder.mkdir()
            (folder/'video.mp4').write_bytes(b'not a real video')
            rows=inventory_directory(Path(d))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['scenario'],'s1')

class SplitToolTests(unittest.TestCase):
    def test_transitive_subject_session_links_prevent_leakage(self):
        rows=[
            {'row_id':'a','label':'0','subject_id':'s1','session_id':'a'},
            {'row_id':'b','label':'1','subject_id':'s1','session_id':'b'},
            {'row_id':'c','label':'0','subject_id':'s2','session_id':'b'}, # transitively linked
            {'row_id':'d','label':'1','subject_id':'s3','session_id':'c'},
            {'row_id':'e','label':'0','subject_id':'s4','session_id':'d'},
            {'row_id':'f','label':'1','subject_id':'s5','session_id':'e'},
        ]
        parts,meta=assign(rows,['subject_id','session_id'])
        self.assertEqual(parts['a'],parts['b'])
        self.assertEqual(parts['b'],parts['c'])
        self.assertEqual(meta['independent_groups'],4)
        self.assertEqual(set(parts.values()),{'train','val','test'})

    def test_missing_group_rejected(self):
        rows=[{'row_id':str(i),'label':'1','subject_id':'' if i==0 else str(i)} for i in range(4)]
        with self.assertRaisesRegex(ValueError,'missing subject_id'):
            assign(rows,['subject_id'])

    def test_single_group_rejected(self):
        rows=[{'row_id':str(i),'label':'1','subject_id':'one'} for i in range(4)]
        with self.assertRaisesRegex(ValueError,'Only 1 independent'):
            assign(rows,['subject_id'])

class EventMetricsTests(unittest.TestCase):
    def test_threshold_from_val_not_test(self):
        rows=[
           {'event_id':'v1','split':'val','label':'1','score':'0.9'},
           {'event_id':'v2','split':'val','label':'1','score':'0.6'},
           {'event_id':'v3','split':'val','label':'0','score':'0.2'},
           {'event_id':'v4','split':'val','label':'0','score':'0.7'},
           {'event_id':'t1','split':'test','label':'1','score':'0.8'},
           {'event_id':'t2','split':'test','label':'0','score':'0.3'},
        ]
        r=evaluate(rows,.0)
        self.assertAlmostEqual(r['threshold_selected_from_validation'],.9)
        self.assertEqual(r['test']['fn'],1)
        self.assertEqual(r['test']['fp'],0)

    def test_all_negative_validation_rejected(self):
        rows=[{'event_id':'v1','split':'val','label':'0','score':'0.4'},
              {'event_id':'t1','split':'test','label':'1','score':'0.5'}]
        with self.assertRaisesRegex(ValueError,'positive events'):
            evaluate(rows,.05)

    def test_repeated_event_rejected(self):
        rows=[{'event_id':'x','split':'val','label':'1','score':'0.7'}]*2
        with self.assertRaisesRegex(ValueError,'Duplicate event_id'):
            evaluate(rows,.1)

if __name__=='__main__':unittest.main()
