import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import numpy as np
from heel_setup_video_v1 import InteractionCandidates,checked,blank_review,validate_review,interval_reference,canonical,packet_id
from heel_setup_interval_server_v1 import Store,make_server,Conflict
from small_expert_review_app.server import sha


def person(x):
    xy=np.full((17,2),[x,100.],float)
    xy[0]=[x,60];xy[5]=[x-15,100];xy[6]=[x+15,100];xy[11]=[x-15,180];xy[12]=[x+15,180]
    xy[13]=[300,220];xy[14]=[310,220];xy[15]=[350,250];xy[16]=[380,250]
    xy[9]=[350,250];xy[10]=[380,250]
    return dict(xy=xy.tolist(),scores=[.9]*17,detector_score=.9)


def interval(a,b,label='unassessable',ident='x'):
    positive=label=='heel_hook_setup_visible'
    return dict(id=ident,start_s=a,end_s=b,label=label,actor='A' if positive else 'unknown',
        target='B' if positive else 'unknown',side='left' if positive else 'unknown',
        evidence=['leg_control','heel_control'] if positive else [],notes='')


def submitted(packet,slot,name,label='heel_hook_setup_visible'):
    r=blank_review(packet,slot);r.update(reviewer_name=name,expert_confirmed=True,
        two_people_single_camera_confirmed=True,prediction_exposure='no',submitted=True,
        intervals=[interval(0,packet['duration_s'],label)])
    return r


class Geometry(unittest.TestCase):
    def setUp(self):self.p=[person(200),person(450)];self.t=InteractionCandidates()
    def test_dwell_past_only(self):
        self.assertFalse(self.t.step(self.p,0)['rows'][0]['pair_relational_temporal'])
        self.assertFalse(self.t.step(self.p,.25)['rows'][0]['pair_relational_temporal'])
        self.assertTrue(self.t.step(self.p,.5)['rows'][0]['pair_relational_temporal'])
    def test_order_swap(self):
        a=self.t.step(self.p,0);b=self.t.step(self.p[::-1],.25)
        self.assertTrue(b['continued']);self.assertEqual(a['rows'][0]['actor_track'],b['rows'][0]['actor_track'])
    def test_gap_resets(self):
        self.t.step(self.p,0);self.t.step(self.p,.25)
        r=self.t.step(self.p,1);self.assertFalse(r['continued']);self.assertFalse(r['rows'][0]['pair_relational_temporal'])
    def test_count_unknown(self):
        for p in ([],self.p[:1],self.p+[person(550)]):self.assertEqual(self.t.step(p,0 if self.t.last_time is None else self.t.last_time+1)['status'],'unknown_person_count')
    def test_upper_missing(self):
        self.p[0]['scores'][0]=.1;self.assertEqual(self.t.step(self.p,0)['status'],'unknown_upper_anchors')
    def test_wrists_missing_unknown(self):
        self.p[0]['scores'][9]=self.p[0]['scores'][10]=.1
        self.assertIsNone(self.t.step(self.p,0)['rows'][0]['hand_foot_only'])
    def test_missing_breaks_dwell(self):
        self.t.step(self.p,0);bad=copy.deepcopy(self.p);bad[0]['scores'][9]=bad[0]['scores'][10]=.1
        self.t.step(bad,.25);r=self.t.step(self.p,.5);self.assertFalse(r['rows'][0]['pair_relational_temporal'])
    def test_association_ambiguity(self):
        self.t.step(self.p,0);p=[person(315),person(335)]
        self.assertEqual(self.t.step(p,.25)['status'],'unknown_temporal_association')
    def test_initial_ambiguity(self):self.assertEqual(self.t.step([person(200),person(205)],0)['status'],'unknown_initial_order')
    def test_distance_translation(self):
        first=self.t.step(self.p,0)['rows'][0]['hand_distance_torso']
        p=copy.deepcopy(self.p)
        for r in p:r['xy']=(np.asarray(r['xy'])+[10,5]).tolist()
        self.assertAlmostEqual(InteractionCandidates().step(p,0)['rows'][0]['hand_distance_torso'],first)
    def test_invalid_time(self):
        for t in (float('nan'),True):
            with self.assertRaises(ValueError):self.t.step(self.p,t)
        self.t.step(self.p,0)
        with self.assertRaises(ValueError):self.t.step(self.p,0)
    def test_no_diagnosis(self):
        r=self.t.step(self.p,0);self.assertIsNone(r['injury_probability']);self.assertFalse(r['setup_determined']);self.assertFalse(r['identity_verified'])
    def test_contract(self):
        p=person(200);p['xy']=[]
        with self.assertRaises(ValueError):checked(p)
    def test_invalid_pixel_unavailable(self):
        p=person(200);p['xy'][9]=[999,40];self.assertFalse(checked(p)[1][9])
    def test_scale_unknown(self):
        self.p[0]['scores'][11]=.1;self.assertEqual(self.t.step(self.p,0)['status'],'unknown_torso_scale')
    def test_leg_relation_filters(self):
        self.p[0]['xy'][13]=self.p[0]['xy'][14]=[100,300]
        row=self.t.step(self.p,0)['rows'][0];self.assertTrue(row['hand_foot_only']);self.assertFalse(row['pair_relational_static'])


class Review(unittest.TestCase):
    def setUp(self):self.p=dict(packet_id='p',duration_s=10.);self.r=blank_review(self.p,'1')
    def test_blank(self):self.assertEqual(validate_review(self.r,self.p,'1')['gaps'],[[0.,10.]])
    def test_submit_complete(self):self.assertTrue(validate_review(submitted(self.p,'1','A'),self.p,'1')['submitted'])
    def test_gap_reject_submit(self):
        r=submitted(self.p,'1','A');r['intervals'][0]['end_s']=8
        with self.assertRaises(ValueError):validate_review(r,self.p,'1')
    def test_overlap(self):
        self.r['intervals']=[interval(0,6),interval(5,10,ident='y')]
        with self.assertRaises(ValueError):validate_review(self.r,self.p,'1')
    def test_malformed_start(self):
        self.r['intervals']=[interval('bad',5),interval(5,10,ident='y')]
        with self.assertRaises(ValueError):validate_review(self.r,self.p,'1')
    def test_evidence_required(self):
        r=submitted(self.p,'1','A');r['intervals'][0]['evidence']=[]
        with self.assertRaises(ValueError):validate_review(r,self.p,'1')
    def test_same_roles_reject(self):
        r=submitted(self.p,'1','A');r['intervals'][0]['target']='A'
        with self.assertRaises(ValueError):validate_review(r,self.p,'1')
    def test_non_target_not_fake_roles(self):
        self.r['intervals']=[interval(0,10)];self.r['intervals'][0]['actor']='A'
        with self.assertRaises(ValueError):validate_review(self.r,self.p,'1')
    def test_no_auto_gt(self):
        r=interval_reference(self.p,self.r,blank_review(self.p,'2'));self.assertIsNone(r['metrics']);self.assertFalse(r['consensus'])
    def test_exposure_excluded(self):
        a,b=submitted(self.p,'1','A'),submitted(self.p,'2','B');b['prediction_exposure']='yes'
        self.assertEqual(interval_reference(self.p,a,b)['status'],'prior_prediction_exposure_not_independent')
    def test_distinct_names(self):self.assertEqual(interval_reference(self.p,submitted(self.p,'1',' A '),submitted(self.p,'2','a'))['status'],'distinct_reviewers_required')
    def test_merge_consensus(self):
        a,b=submitted(self.p,'1','A'),submitted(self.p,'2','B')
        b['intervals']=[interval(0,5,'heel_hook_setup_visible'),interval(5,10,'heel_hook_setup_visible','y')]
        ref=interval_reference(self.p,a,b);self.assertEqual(len(ref['consensus']),1);self.assertTrue(ref['consensus'][0]['onset_censored']);self.assertTrue(ref['consensus'][0]['offset_censored'])
    def test_disagreement(self):
        ref=interval_reference(self.p,submitted(self.p,'1','A'),submitted(self.p,'2','B','other_leg_control'))
        self.assertFalse(ref['consensus']);self.assertEqual(ref['agreed_assessable_s'],0)
    def test_unassessable_excluded(self):
        ref=interval_reference(self.p,submitted(self.p,'1','A','unassessable'),submitted(self.p,'2','B','unassessable'));self.assertEqual(ref['agreed_assessable_s'],0)
    def test_provenance(self):
        self.r['model_assisted']=True
        with self.assertRaises(ValueError):validate_review(self.r,self.p,'1')
    def test_boolean_time(self):
        self.r['intervals']=[interval(True,10)]
        with self.assertRaises(ValueError):validate_review(self.r,self.p,'1')
    def test_micro_gap_reject_submit(self):
        r=submitted(self.p,'1','A');r['intervals']=[interval(0,5),interval(5.0000001,10,ident='y')]
        with self.assertRaises(ValueError):validate_review(r,self.p,'1')


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);packet=self.root/'packet';packet.mkdir();(packet/'frames').mkdir()
        (packet/'context.mp4').write_bytes(b'fake only for API tests');p=dict(schema=1,duration_s=10.,frames=[],context_sha256=sha(packet/'context.mp4'));p['packet_id']=packet_id(p);(packet/'packet.json').write_bytes(canonical(p))
        self.store=Store(packet,self.root/'reviews');self.server=make_server(self.store,0);self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start();self.base=f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):self.server.shutdown();self.server.server_close();self.thread.join();self.tmp.cleanup()
    def get(self,path,slot='1',token=None):
        return urlopen(Request(self.base+path,headers={'X-Review-Slot':slot,'X-Review-Access':token or self.store.access['tokens'][slot]}))
    def test_slots_separate(self):
        old=self.store.load('1');r=copy.deepcopy(old['review']);r['notes']='one';self.store.save('1',r,old['revision']);self.assertEqual(self.store.load('2')['review']['notes'],'')
    def test_conflict(self):
        old=self.store.load('1');r=copy.deepcopy(old['review']);r['notes']='x';self.store.save('1',r,old['revision'])
        with self.assertRaises(Conflict):self.store.save('1',old['review'],old['revision'])
    def test_tamper(self):
        old=self.store.load('1');p=self.store.directory('1')/'revisions'/f"{old['revision']}.json";p.write_bytes(b'{}')
        with self.assertRaises(ValueError):self.store.load('1')
    def test_bad_access(self):
        with self.assertRaises(HTTPError) as e:self.get('/api/session',token='wrong')
        self.assertEqual(e.exception.code,403)
    def test_no_prediction_route(self):
        with self.assertRaises(HTTPError) as e:self.get('/predictions.json')
        self.assertEqual(e.exception.code,404)
    def test_raw_only_status(self):
        with self.get('/api/evaluation') as r:data=json.load(r)
        self.assertIsNone(data['metrics']);self.assertNotIn('consensus',data)
    def test_csrf_required(self):
        request=Request(self.base+'/api/save',data=b'{}',headers={'X-Review-Slot':'1','X-Review-Access':self.store.access['tokens']['1'],'Content-Type':'application/json'},method='POST')
        with self.assertRaises(HTTPError) as e:urlopen(request)
        self.assertEqual(e.exception.code,403)
    def test_atomic_history(self):
        old=self.store.load('1');r=copy.deepcopy(old['review']);r['notes']='new';new=self.store.save('1',r,old['revision'])
        commit=json.loads((self.store.directory('1')/'revisions'/f"{new['revision']}.json").read_text());self.assertEqual(commit['parent_revision'],old['revision'])


if __name__=='__main__':unittest.main()
