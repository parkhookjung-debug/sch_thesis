"""A separately versioned draft must not count as a fresh human answer."""
import copy
import json
import unittest
from heel_semantic_recheck_v55 import subset,IDS
from heel_semantic_v34 import blank,validate,packet_id


def fixture():
    p=dict(clips=[dict(id=i,duration_s=2.,frame_times_s=[0.,1.],draft_segments=[dict(id='a',start_s=0.,end_s=2.,suggested_label='unreviewed')]) for i in IDS],
        frames=[dict(key=i,image_sha256='0'*64) for i in IDS],media={i:dict(video='media/'+i+'.mp4',sha256='0'*64) for i in IDS},taxonomy={})
    p['packet_id']=packet_id(p);r=blank(p,'1');r['reviewer_name']='Private reviewer name'
    for c in r['clips'].values():
        c['scene']='two_target_athletes';c['segments'][0].update(label='heel_control_visible',reviewed=True,evidence=['heel_control','leg_control'])
    r['submitted']=True;return p,r


class SemanticRecheckTest(unittest.TestCase):
    def test_exact_three_clip_scope(self):
        p,r=fixture();s=subset(p,r,'a'*64)
        self.assertEqual([c['id'] for c in s['clips']],list(IDS));self.assertEqual(set(s['media']),set(IDS))

    def test_prior_proposals_not_confirmed(self):
        p,r=fixture();s=subset(p,r,'a'*64);new=blank(s,'1');v=validate(new,s,'1',False)
        self.assertEqual(v['pending_segments'],3);self.assertFalse(v['submitted'])
        self.assertTrue(all(not d['verified'] for c in s['clips'] for d in c['draft_segments']))

    def test_inputs_unchanged(self):
        p,r=fixture();old=copy.deepcopy((p,r));subset(p,r,'a'*64)
        self.assertEqual((p,r),old)

    def test_private_name_not_copied(self):
        p,r=fixture();s=subset(p,r,'a'*64)
        self.assertNotIn(r['reviewer_name'],json.dumps(s));self.assertNotIn('reviewer_name',s)

    def test_evidence_only_proposal(self):
        p,r=fixture();s=subset(p,r,'a'*64)
        self.assertEqual(s['clips'][0]['draft_segments'][0]['suggested_evidence'],['heel_control','leg_control'])
        self.assertEqual(blank(s,'1')['clips'][IDS[0]]['segments'][0]['evidence'],[])

    def test_new_packet_identity(self):
        p,r=fixture();s=subset(p,r,'a'*64);raw=dict(s);ident=raw.pop('packet_id')
        self.assertEqual(packet_id(raw),ident);self.assertNotEqual(p['packet_id'],ident)

    def test_unsubmitted_and_missing_reference_rejected(self):
        p,r=fixture();r['submitted']=False
        with self.assertRaises(ValueError):subset(p,r,'a'*64)
        r['submitted']=True;r['clips'].pop(IDS[0])
        with self.assertRaises(ValueError):subset(p,r,'a'*64)

    def test_reference_clock_and_purpose_preserved(self):
        p,r=fixture();s=subset(p,r,'a'*64)
        self.assertEqual(s['clips'][0]['frame_times_s'],p['clips'][0]['frame_times_s'])
        self.assertEqual(s['clips'][0]['draft_segments'][0]['end_s'],2.)
        self.assertFalse(s['independent_test']);self.assertFalse(s['optimizer_approved'])


if __name__=='__main__':unittest.main()
