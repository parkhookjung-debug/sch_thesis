import copy
import unittest

from lower_candidate_review_audit_v23 import analyze
from lower_candidate_review_v21 import blank,packet_id


def fixture(points):
    p=dict(purpose='training_development_not_evaluation',media={},frames=[dict(key='f',case='one_source',
        width=640,height=360,image_sha256='test',proposals=[dict(id=str(i),xy=xy,
            auto_draft=dict(kind=k,owner=o,xy=xy,verified=False)) for i,(k,o,xy) in enumerate(points)])])
    p['packet_id']=packet_id(p);r=blank(p,'1');r['submitted']=True;r['descriptors']['one_source'].update(A='A',B='B')
    r['frames']['f']['scope']='two_athletes'
    for i,(k,o,xy) in enumerate(points):r['frames']['f']['labels'][str(i)].update(kind=k,owner=o,xy=xy)
    return p,r


class AuditTests(unittest.TestCase):
    def test_unchanged_acceptance_not_accuracy(self):
        p,r=fixture([('knee','A',[10.,20.])]);s=analyze(p,r)['summary']
        self.assertEqual(s['human_actions'],{'accepted_ai_draft':1});self.assertIsNone(s['independent_accuracy'])
        self.assertIsNone(s['before_after_learning_result']);self.assertEqual(s['training_steps'],0)

    def test_capacity_over_four_knees(self):
        p,r=fixture([('knee','unknown',[30.*i+10,30.]) for i in range(5)])
        a=analyze(p,r);self.assertEqual(a['summary']['quarantine_frames'],['f'])
        self.assertEqual(a['safe_candidate_export']['rows'],[])

    def test_owner_capacity(self):
        p,r=fixture([('ankle','A',[30.*i+10,30.]) for i in range(3)])
        self.assertIn('known_owner_kind_capacity',[w['code'] for w in analyze(p,r)['frames'][0]['warnings']])

    def test_close_duplicates_not_merged(self):
        p,r=fixture([('knee','A',[20.,20.]),('knee','A',[23.,22.])]);original=copy.deepcopy(r)
        a=analyze(p,r);self.assertEqual(r,original);self.assertEqual(len(a['frames'][0]['labels']),2)
        self.assertTrue(a['frames'][0]['warnings']);self.assertEqual(a['summary']['quarantine_positive_labels'],2)

    def test_opposite_owner_near_points_not_automatic_duplicate(self):
        p,r=fixture([('knee','A',[20.,20.]),('knee','B',[21.,20.])])
        self.assertFalse(analyze(p,r)['frames'][0]['warnings'])

    def test_exclusion_not_negative(self):
        p,r=fixture([('knee','A',[20.,20.])]);r['frames']['f']['labels']['0'].update(kind='uncertain',owner=None)
        s=analyze(p,r)['summary'];self.assertEqual(s['explicit_nonjoint_labels'],0);self.assertEqual(s['positive_labels'],0)

    def test_unknown_owner_separate(self):
        p,r=fixture([('knee','unknown',[20.,20.])]);s=analyze(p,r)['summary']
        self.assertEqual(s['known_owner_labels'],0);self.assertEqual(s['unknown_owner_labels'],1)

    def test_correction_distinguished(self):
        p,r=fixture([('knee','A',[20.,20.])]);r['frames']['f']['labels']['0']['xy']=[80.,20.]
        self.assertEqual(analyze(p,r)['summary']['human_actions'],{'corrected_ai_draft':1})

    def test_actual_negative_explicit(self):
        p,r=fixture([('knee','A',[20.,20.])]);r['frames']['f']['labels']['0'].update(kind='nonjoint',owner=None)
        self.assertEqual(analyze(p,r)['summary']['explicit_nonjoint_labels'],1)

    def test_incomplete_cannot_audit(self):
        p,r=fixture([('knee','A',[20.,20.])]);r['submitted']=False
        with self.assertRaises(ValueError):analyze(p,r)

    def test_qa_not_actual_reference(self):
        p,r=fixture([('knee','A',[20.,20.])]);r['annotation_source']='qa'
        with self.assertRaises(ValueError):analyze(p,r)

    def test_original_answers_unchanged(self):
        p,r=fixture([('knee','A',[20.,20.])]);old=copy.deepcopy((p,r));analyze(p,r)
        self.assertEqual((p,r),old)


if __name__=='__main__':unittest.main()
