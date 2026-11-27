import copy
import tempfile
import unittest
from pathlib import Path

from ai_video_labels import validate, ownership_records, reserve_against_eval, inside, require_trainable, validate_revision


def fixture():
    p=dict(id='p1',owner='A',kind='knee',xy=[30,20],uncertainty_radius_px=10,
           side='unknown',status='visible',review_origin='AI_visual_approximation')
    athlete=dict(head=[20,10],torso=[20,25],appearance='dark',identity_scope='local')
    f=dict(id='frame',video_id='video',image_file='frames/f.png',image_sha256='a'*64,
           width=640,height=360,people_visible=2,referee_visible=False,
           training_eligible=False,usage_permission='unverified',leakage_group='pool',
           source_group_independence_verified=False,athletes={'A':athlete,'B':copy.deepcopy(athlete)},points=[p])
    return dict(schema_version=1,dataset_kind='ai_visible_ownership_candidates',
                label_origin='AI_visual_approximation',independent_ground_truth=False,
                training_eligible=False,identity_verified=False,coco_pose_export_eligible=False,
                split='ai_weak_train_candidate_only',independent_accuracy=None,risk_label=None,
                reserved_source_groups=['pool'],frames=[f])


class AnnotationTests(unittest.TestCase):
    def test_valid_owned_point_count(self):
        self.assertEqual(validate(fixture())['visible_owned_lower_points'],1)

    def test_no_training_accuracy(self):
        self.assertEqual(validate(fixture())['trainable_points'],0)
        with self.assertRaises(ValueError): require_trainable(fixture())

    def test_gt_or_identity_promotion_rejected(self):
        for key in ('independent_ground_truth','training_eligible','identity_verified','coco_pose_export_eligible'):
            d=fixture();d[key]=True
            with self.subTest(key=key),self.assertRaises(ValueError):validate(d)

    def test_human_origin_rejected(self):
        d=fixture();d['label_origin']='human_reviewed'
        with self.assertRaises(ValueError):validate(d)

    def test_test_split_rejected(self):
        d=fixture();d['split']='test'
        with self.assertRaises(ValueError):validate(d)

    def test_risk_or_accuracy_rejected(self):
        for key in ('risk_label','independent_accuracy'):
            d=fixture();d[key]=.9
            with self.subTest(key=key),self.assertRaises(ValueError):validate(d)

    def test_referee_rejected(self):
        d=fixture();d['frames'][0]['referee_visible']=True
        with self.assertRaises(ValueError):validate(d)

    def test_third_person_rejected(self):
        d=fixture();d['frames'][0]['people_visible']=3
        with self.assertRaises(ValueError):validate(d)

    def test_permission_promotion_rejected(self):
        d=fixture();d['frames'][0]['usage_permission']='approved'
        with self.assertRaises(ValueError):validate(d)

    def test_source_pool_independence_rejected(self):
        d=fixture();d['frames'][0]['source_group_independence_verified']=True
        with self.assertRaises(ValueError):validate(d)

    def test_hidden_coordinate_rejected(self):
        d=fixture();d['frames'][0]['points'][0]['status']='withheld'
        with self.assertRaises(ValueError):validate(d)

    def test_withheld_null_is_not_exported(self):
        d=fixture();p=d['frames'][0]['points'][0];p.update(status='withheld',xy=None,uncertainty_radius_px=None)
        self.assertEqual(validate(d)['withheld_slots'],1)
        self.assertEqual(ownership_records(d),[])

    def test_uncertain_owner_is_not_exported(self):
        d=fixture();d['frames'][0]['points'][0].update(status='owner_uncertain',owner=None)
        self.assertEqual(validate(d)['owner_uncertain_points'],1)
        self.assertEqual(ownership_records(d),[])

    def test_uncertain_owner_not_allowed_known_id(self):
        d=fixture();d['frames'][0]['points'][0]['status']='owner_uncertain'
        with self.assertRaises(ValueError):validate(d)

    def test_visible_without_owner_rejected(self):
        d=fixture();d['frames'][0]['points'][0]['owner']=None
        with self.assertRaises(ValueError):validate(d)

    def test_side_guess_rejected(self):
        d=fixture();d['frames'][0]['points'][0]['side']='left'
        with self.assertRaises(ValueError):validate(d)

    def test_nonfinite_and_outside_rejected(self):
        for xy in ([float('nan'),20],[640,20],[-1,20],[True,20]):
            d=fixture();d['frames'][0]['points'][0]['xy']=xy
            with self.subTest(xy=xy),self.assertRaises(ValueError):validate(d)

    def test_bad_radius_rejected(self):
        for radius in (0,65,float('inf'),True):
            d=fixture();d['frames'][0]['points'][0]['uncertainty_radius_px']=radius
            with self.subTest(radius=radius),self.assertRaises(ValueError):validate(d)

    def test_duplicate_frame_or_point_rejected(self):
        d=fixture();d['frames'].append(copy.deepcopy(d['frames'][0]))
        with self.assertRaises(ValueError):validate(d)
        d=fixture();d['frames'][0]['points'].append(copy.deepcopy(d['frames'][0]['points'][0]))
        with self.assertRaises(ValueError):validate(d)

    def test_revision_requires_parent_and_preserves_weak_status(self):
        d=fixture();d['label_origin']='user_revision_of_AI_candidate'
        with self.assertRaises(ValueError):validate(d)
        d['parent_ai_sha256']='a'*64;d['frames'][0]['points'][0]['review_origin']='user_candidate_edit'
        self.assertEqual(validate(d)['trainable_points'],0)

    def test_user_edits_not_in_ai_original(self):
        d=fixture();d['frames'][0]['points'][0]['review_origin']='user_candidate_edit'
        with self.assertRaises(ValueError):validate(d)

    def test_eval_leakage_at_frame_video_or_pool(self):
        for kwargs in (dict(video_ids=['video']),dict(leakage_groups=['pool']),dict(image_hashes=['a'*64])):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):reserve_against_eval(fixture(),**kwargs)
        reserve_against_eval(fixture(),video_ids=['other'],leakage_groups=['other'])

    def test_export_has_visible_only_and_weak_provenance(self):
        row=ownership_records(fixture())[0]
        self.assertFalse(row['training_eligible']);self.assertFalse(row['independent_ground_truth'])
        self.assertEqual(row['side'],'unknown');self.assertEqual(row['owner'],'A')

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):inside(t,'../outside.png')
            self.assertEqual(inside(t,'inside.png'),Path(t).resolve()/'inside.png')

    def test_revision_source_and_parent_guard(self):
        original=fixture();d=copy.deepcopy(original)
        d.update(label_origin='user_revision_of_AI_candidate',parent_ai_sha256='b'*64)
        validate_revision(d,original,'b'*64)
        d['frames'][0]['video_id']='other'
        with self.assertRaises(ValueError):validate_revision(d,original,'b'*64)
        with self.assertRaises(ValueError):validate_revision(d,original,'c'*64)

    def test_revision_changed_ai_point_requires_edit_provenance(self):
        original=fixture();d=copy.deepcopy(original)
        d.update(label_origin='user_revision_of_AI_candidate',parent_ai_sha256='b'*64)
        d['frames'][0]['points'][0]['xy']=[35,20]
        with self.assertRaises(ValueError):validate_revision(d,original,'b'*64)
        d['frames'][0]['points'][0]['review_origin']='user_candidate_edit'
        validate_revision(d,original,'b'*64)

    def test_revision_can_edit_anchor_but_not_appearance(self):
        original=fixture();d=copy.deepcopy(original)
        d.update(label_origin='user_revision_of_AI_candidate',parent_ai_sha256='b'*64)
        d['frames'][0]['athletes']['A']['head']=[25,10]
        validate_revision(d,original,'b'*64)
        d['frames'][0]['athletes']['A']['appearance']='other'
        with self.assertRaises(ValueError):validate_revision(d,original,'b'*64)


if __name__=='__main__': unittest.main()
