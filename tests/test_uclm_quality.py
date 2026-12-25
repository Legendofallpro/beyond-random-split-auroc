import unittest
from tools.uclm_quality import inspect_labels, dhash


def annotation():
    return {'video':[{'id':1,'width':100,'height':80,'time_stamp':0}],
            'categories':[{'id':1,'name':'Person'},{'id':2,'name':'Handgun'}],
            'annotations':[{'id':1,'image_id':1,'category_id':2,'position':[20,30,10,15]}]}

class LabelQualityTests(unittest.TestCase):
    def test_local_ids_mapped_to_name(self):
        r=inspect_labels(annotation())
        self.assertEqual(r['class_instances'],{'Handgun':1})
        self.assertEqual(r['issue_counts'],{})
        self.assertEqual(r['frames_with_handgun'],1)

    def test_invalid_boxes_orphans_and_categories(self):
        a=annotation()
        a['annotations'] += [
            dict(id=2,image_id=1,category_id=2,position=[95,0,10,5]),
            dict(id=3,image_id=7,category_id=2,position=[0,0,-1,4]),
            dict(id=4,image_id=1,category_id=9,position=[0,0,1,float('nan')])]
        r=inspect_labels(a)
        for issue in ('out_of_bounds_box','orphan_image_id','invalid_box','unknown_category_id'):
            self.assertGreater(r['issue_counts'][issue],0)

    def test_duplicates_and_empty_frames(self):
        a=annotation();a['annotations'].append(a['annotations'][0].copy())
        a['video'].append(dict(id=2,width=100,height=80,time_stamp=.04))
        r=inspect_labels(a)
        self.assertEqual(r['issue_counts']['duplicate_annotation_id'],1)
        self.assertEqual(r['issue_counts']['duplicate_annotation'],1)
        self.assertEqual(r['empty_annotation_frames'],1)

    def test_malformed_records_fail_with_schema_error(self):
        malformed=[]
        a=annotation();a['annotations'][0].pop('id');malformed.append(a)
        a=annotation();a['video'][0].pop('width');malformed.append(a)
        a=annotation();a['video'][0]['width']='100';malformed.append(a)
        a=annotation();a['categories'][0]['name']=None;malformed.append(a)
        a=annotation();a['video'][0]['id']=None;malformed.append(a)
        a=annotation();a['annotations'][0]['image_id']=None;malformed.append(a)
        a=annotation();a['categories'][0]=None;malformed.append(a)
        malformed.append([])
        for obj in malformed:
            with self.subTest(obj=obj),self.assertRaisesRegex(ValueError,'schema'):
                inspect_labels(obj)

    def test_boolean_geometry_and_time_are_not_numbers(self):
        a=annotation();a['video'][0]['time_stamp']=False;a['annotations'][0]['position'][2]=True
        r=inspect_labels(a)
        self.assertEqual(r['issue_counts']['invalid_box'],1)
        self.assertEqual(r['issue_counts']['invalid_or_nonincreasing_timestamp'],1)
