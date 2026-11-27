import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from heel_setup_geometry_probe_v1 import write
from lower_aux_data_v25 import KEYPOINTS, POLICY, labels, pose, selection, transform, xy_transform, iou, acquire
from lower_aux_score_v25 import method_score, aggregate
from lower_aux_screen_v25 import screen


def fixture(overlap=False):
    image=dict(id=1,width=640,height=360,license=4)
    annotations=[]
    for i,x in enumerate((100,500)):
        xy=np.tile([x,120.,2.],(17,1))
        xy[[5,6],1]=80.;xy[[11,12],1]=160.
        xy[13,:2]=[x-10,220];xy[14,:2]=[x+10,220]
        xy[15,:2]=[x-10,300];xy[16,:2]=[x+10,300]
        xy[[7,8,9,10],1]=50.
        annotations.append(dict(id=i+10,image_id=1,category_id=1,iscrowd=0,
            bbox=[100 if overlap else x-30,40,200 if overlap else 60,280],keypoints=xy.ravel().tolist()))
    return dict(image=image, annotations=annotations)


def row_fixture():
    _, t=transform(Image.new('RGB',(640,360)))
    row=fixture();return dict(key='fixture',stratum='separated',**labels(row,t))


def predicted(row):
    out=[]
    for p in row['people']:
        xy=np.tile(p['torso'],(17,1));scores=np.ones(17)
        xy[[5,6]]=np.asarray(p['torso'])+[0,-40]
        xy[[11,12]]=np.asarray(p['torso'])+[0,40]
        for g in p['points']:xy[g['joint']]=g['xy']
        out.append(dict(xy=xy.tolist(),scores=scores.tolist()))
    return out


class AuxiliaryDataTests(unittest.TestCase):
    def test_pixel_center_transform(self):
        _,t=transform(Image.new('RGB',(641,359)))
        self.assertEqual(t['resized'],[640,358])
        self.assertTrue(np.allclose(xy_transform([0,0],t),[.5*640/641-.5,.5*358/359-.5+1]))

    def test_full_image_no_crop(self):
        out,t=transform(Image.new('RGB',(100,200),'red'))
        self.assertEqual(out.size,(640,360));self.assertEqual(t['resized'],[180,360])
        self.assertEqual(t['offset'],[230,0]);self.assertEqual(out.getpixel((320,180)),(255,0,0))

    def test_visibility_not_confidence(self):
        f=fixture();f['annotations'][0]['keypoints'][2]=.8
        with self.assertRaises(ValueError):pose(f['annotations'][0],f['image'])

    def test_unknown_must_be_zero(self):
        f=fixture();f['annotations'][0]['keypoints'][2]=0
        with self.assertRaises(ValueError):pose(f['annotations'][0],f['image'])

    def test_coordinate_bounds(self):
        f=fixture();f['annotations'][0]['keypoints'][0]=640
        with self.assertRaises(ValueError):pose(f['annotations'][0],f['image'])

    def test_nonfinite_coordinates(self):
        f=fixture();f['annotations'][0]['keypoints'][0]=float('nan')
        with self.assertRaises(ValueError):pose(f['annotations'][0],f['image'])

    def test_negative_proxy_provenance_and_gate(self):
        row=row_fixture();self.assertEqual(len(row['negatives']),8)
        self.assertTrue(all('derived_visible_human' in p['provenance'] for p in row['negatives']))
        self.assertTrue(all(p['optimizer_approved'] is False for p in row['negatives']))

    def test_occluded_lower_blocks_all_negatives(self):
        f=fixture();f['annotations'][1]['keypoints'][13*3+2]=1
        _,t=transform(Image.new('RGB',(640,360)))
        self.assertEqual(labels(f,t)['negatives'],[])

    def test_unknown_lower_blocks_negatives(self):
        f=fixture();f['annotations'][1]['keypoints'][13*3:13*3+3]=[0,0,0]
        _,t=transform(Image.new('RGB',(640,360)))
        self.assertEqual(labels(f,t)['negatives'],[])

    def test_cross_person_proximity_blocks_negative(self):
        f=fixture();f['annotations'][0]['keypoints'][7*3:7*3+2]=[500,220]
        _,t=transform(Image.new('RGB',(640,360)))
        self.assertEqual(len(labels(f,t)['negatives']),7)

    def test_license_and_exact_two_selection(self):
        keypoints=dict(categories=[dict(id=1,keypoints=list(KEYPOINTS))],
            licenses=[dict(id=4,url='http://creativecommons.org/licenses/by/2.0/'),
                      dict(id=5,url='http://creativecommons.org/licenses/by-sa/2.0/')],images=[],annotations=[])
        instances=dict(annotations=[])
        for ident in range(1,14):
            f=fixture(ident<=2);f['image']['id']=ident
            if ident==13:f['image']['license']=6
            keypoints['images'].append(f['image'])
            for j,a in enumerate(f['annotations']):
                a['id']=ident*10+j;a['image_id']=ident
                keypoints['annotations'].append(a);instances['annotations'].append(a)
        plan=selection(keypoints,instances)
        self.assertEqual(len(plan['selected']),8)
        self.assertEqual(plan['available_per_stratum'],dict(overlap=2,separated=10))
        self.assertFalse(plan['optimizer_approved'])
        # A third instance, even without keypoints, must disqualify the image.
        instances['annotations'].append(dict(id=999,image_id=1,category_id=1,iscrowd=0,bbox=[0,0,10,10]))
        with self.assertRaises(ValueError):selection(keypoints,instances)

    def test_iou_not_contact_ground_truth(self):
        self.assertEqual(iou([0,0,10,10],[20,20,10,10]),0)
        self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1)
        self.assertIn('bbox',POLICY['selection'])

    def test_acquire_changed_cache_rejected_without_network(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);(p/'data.json').write_text('{}')
            write(p/'acquisition.json',dict(files={'data.json':'wrong'}))
            with patch('lower_aux_data_v25.RangeFile',side_effect=AssertionError('Network prohibited')):
                with self.assertRaises(ValueError):acquire(p)

    def test_screen_cannot_be_changed_after_inference(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);write(p/'inference_plan.json',{})
            with self.assertRaises(ValueError):screen(p)


class AuxiliaryScoreTests(unittest.TestCase):
    def test_perfect_matching(self):
        row=row_fixture();r=method_score(row,predicted(row))
        self.assertEqual(r['scores']['visible_owner_10px']['hits'],8)
        self.assertEqual(r['proxy_negative_false_alarms'],0)

    def test_missing_person_not_dropped(self):
        row=row_fixture();r=method_score(row,predicted(row)[:1])
        self.assertEqual(r['scores']['visible_position_10px']['reference_points'],8)
        self.assertEqual(r['scores']['visible_position_10px']['hits'],0)
        self.assertFalse(r['pair_available'])

    def test_extra_person_not_forced_to_two(self):
        row=row_fixture();p=predicted(row);r=method_score(row,p+p[:1])
        self.assertEqual(r['scores']['visible_position_10px']['hits'],0)
        self.assertEqual(r['retained_people'],3)

    def test_owner_is_not_detector_slot(self):
        row=row_fixture();r=method_score(row,list(reversed(predicted(row))))
        self.assertEqual(r['owner_mapping']['mapping'],{0:'B',1:'A'})
        self.assertEqual(r['scores']['visible_owner_10px']['hits'],8)

    def test_kind_mistakes_are_not_hits(self):
        row=row_fixture();p=predicted(row)
        for v in p:
            v['xy'][13],v['xy'][15]=v['xy'][15],v['xy'][13]
            v['xy'][14],v['xy'][16]=v['xy'][16],v['xy'][14]
        self.assertEqual(method_score(row,p)['scores']['visible_position_10px']['hits'],0)

    def test_occluded_separate_denominator(self):
        row=row_fixture();row['people'][0]['points'][0]['visibility']=1
        r=method_score(row,predicted(row))
        self.assertEqual(r['scores']['visible_position_10px']['reference_points'],7)
        self.assertEqual(r['scores']['occluded_annotated_position_10px']['reference_points'],1)

    def test_ambiguous_upper_does_not_raise_owner_hit(self):
        row=row_fixture();p=predicted(row)
        for v in p:
            for j in (5,6,11,12):v['scores'][j]=0
        r=method_score(row,p)
        self.assertEqual(r['scores']['visible_position_10px']['hits'],8)
        self.assertEqual(r['scores']['visible_owner_10px']['hits'],0)

    def test_negative_trigger_is_proxy_not_all_false_positives(self):
        row=row_fixture();p=predicted(row);p[0]['xy'][13]=row['negatives'][0]['xy']
        r=method_score(row,p)
        self.assertGreaterEqual(r['proxy_negative_false_alarms'],1)
        self.assertEqual(r['proxy_negative_count'],8)

    def test_aggregate_keeps_failures(self):
        row=row_fixture();good=method_score(row,predicted(row));bad=method_score(row,[])
        rows=[dict(methods=dict(rtmo=good,rtmw=good)),dict(methods=dict(rtmo=bad,rtmw=bad))]
        totals=aggregate(rows)['rtmw']
        self.assertEqual(totals['scores']['visible_owner_10px']['hits'],8)
        self.assertEqual(totals['scores']['visible_owner_10px']['reference_points'],16)
        self.assertEqual(totals['two_person_pairs'],1)

    def test_empty_stratum_no_fake_zero_rate(self):
        self.assertIsNone(aggregate([])['rtmw']['proxy_negative_rate'])


if __name__=='__main__':unittest.main()
