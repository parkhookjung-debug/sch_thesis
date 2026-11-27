import copy
import unittest
from heel_setup_review_result_v1 import summarize,markdown
from test_heel_setup_video_v1 import submitted,interval


class Result(unittest.TestCase):
    def setUp(self):
        self.p=dict(packet_id='p',duration_s=10.,source_start_s=100.,source_end_s=110.,source_title='match')
        self.heads={s:dict(revision=s*64,review=submitted(self.p,s,'reviewer'+s)) for s in ('1','2')}
        for h in self.heads.values():h['review']['intervals']=[interval(0,8,'unassessable'),interval(8,10,'heel_hook_setup_visible','p')]
    def test_agreement_not_accuracy(self):
        r=summarize(self.p,self.heads);self.assertEqual(r['agreement']['all_label_role_agreement_pct'],100.);self.assertIsNone(r['model_accuracy']);self.assertFalse(r['agreement']['is_model_accuracy'])
    def test_unknown_not_negative(self):
        a=summarize(self.p,self.heads)['agreement'];self.assertEqual(a['agreed_target_negative_s'],0);self.assertEqual(a['agreed_assessable_pct'],20.)
    def test_onset_not_proven(self):
        row=summarize(self.p,self.heads)['positive_segments'][0];self.assertEqual(row['onset_status'],'preceding_unassessable_not_confirmed_onset');self.assertFalse(row['warning_latency_evaluable'])
    def test_end_censored(self):self.assertEqual(summarize(self.p,self.heads)['positive_segments'][0]['offset_status'],'clip_end_censored')
    def test_source_time(self):
        row=summarize(self.p,self.heads)['positive_segments'][0];self.assertEqual((row['source_start_s'],row['source_end_s']),(108.,110.))
    def test_clip_start(self):
        for h in self.heads.values():h['review']['intervals']=[interval(0,10,'heel_hook_setup_visible')]
        self.assertEqual(summarize(self.p,self.heads)['positive_segments'][0]['onset_status'],'clip_start_censored')
    def test_disagreement_preserved(self):
        self.heads['2']['review']['intervals'][1]['side']='right';r=summarize(self.p,self.heads)
        self.assertEqual(r['agreement']['disagreement_duration_s'],2);self.assertFalse(r['positive_segments']);self.assertEqual(r['agreement']['agreed_assessable_s'],0)
    def test_exposure_blocks(self):
        self.heads['2']['review']['prediction_exposure']='yes';r=summarize(self.p,self.heads);self.assertIsNone(r['agreement']);self.assertEqual(r['reference']['status'],'prior_prediction_exposure_not_independent')
    def test_same_name_blocks(self):
        self.heads['2']['review']['reviewer_name']='reviewer1';self.assertIsNone(summarize(self.p,self.heads)['agreement'])
    def test_draft_blocks(self):
        self.heads['2']['review']['submitted']=False;self.assertIsNone(summarize(self.p,self.heads)['agreement'])
    def test_does_not_modify(self):
        before=copy.deepcopy(self.heads);summarize(self.p,self.heads);self.assertEqual(before,self.heads)
    def test_report_no_expert_names(self):
        report=markdown(summarize(self.p,self.heads));self.assertNotIn('reviewer1',report);self.assertIn('모델 정확도 아님',report)
    def test_confirmed_negative_transition(self):
        for h in self.heads.values():h['review']['intervals'][0]=interval(0,8,'no_visible_setup')
        r=summarize(self.p,self.heads);self.assertEqual(r['agreement']['agreed_target_negative_s'],8);self.assertEqual(r['positive_segments'][0]['onset_status'],'annotated_visible_transition_not_mechanical_onset')
    def test_injury_not_verified(self):
        r=summarize(self.p,self.heads);self.assertIsNone(r['injury_probability']);self.assertFalse(r['positive_segments'][0]['injury_outcome_verified']);self.assertFalse(r['ground_truth_approved'])


if __name__=='__main__':unittest.main()
