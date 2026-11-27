"""Synthetic engineering tests. These are NOT expert annotations or research accuracy."""
import copy
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from small_expert_review_v1 import KEYS,JOINTS,blank,canonical,evaluate,packet_id,references,validate,owner_mapping
from small_expert_review_app.server import Store,Conflict,make_server


def fixture():
    p=dict(schema=1,frames=[dict(key=k,width=640,height=360) for k in KEYS],methods=['RTMO','BUCTD_independent80'])
    p['packet_id']=packet_id(p);reviews=[blank(p,s) for s in ('1','2')];pred={}
    for slot,r in enumerate(reviews):
        r.update(reviewer_name=f'SYNTHETIC_QA_{slot}',expert_confirmed=True,prediction_exposure='no',submitted=True)
        for frame in r['frames'].values():
            for a in ('A','B'):
                person=frame['athletes'][a];person['identity']='identifiable'
                for i,j in enumerate(JOINTS):person['points'][j]=dict(state='visible',xy=[100+300*(a=='B')+i*5,80+i*35])
    for k in KEYS:
        points=[dict(owner=o,kind='knee' if 'knee' in j else 'ankle',joint_index={'left_knee':13,'right_knee':14,'left_ankle':15,'right_ankle':16}[j],xy=copy.deepcopy(reviews[0]['frames'][k]['athletes'][a]['points'][j]['xy'])) for o,a in enumerate('AB') for j in JOINTS[1:]]
        pred[k]=dict(target_noses=[[100,80],[400,80]],conditions={m:copy.deepcopy(points) for m in p['methods']})
    return p,reviews,pred


class CoreTests(unittest.TestCase):
    def setUp(self):self.p,self.r,self.pred=fixture()
    def eval(self):return evaluate(self.p,*self.r,self.pred)
    def point(self):return self.r[0]['frames'][KEYS[0]]['athletes']['A']['points']['left_knee']
    def test_blank_pending(self):
        result=evaluate(self.p,blank(self.p,'1'),blank(self.p,'2'),self.pred)
        self.assertIsNone(result['metrics']);self.assertIsNone(result['clinical_warning'])
    def test_blank_progress(self):self.assertEqual(validate(blank(self.p,'1'),self.p,'1')['reviewed'],0)
    def test_invalid_slot(self):
        with self.assertRaises(ValueError):blank(self.p,'3')
    def test_completed(self):self.assertEqual(validate(self.r[0],self.p,'1')['reviewed'],30)
    def test_immutable(self):
        self.r[0]['model_assisted']=True
        with self.assertRaises(ValueError):validate(self.r[0],self.p,'1')
    def test_hidden_coordinate_rejected(self):
        self.point()['state']='occluded'
        with self.assertRaises(ValueError):validate(self.r[0],self.p,'1')
    def test_invalid_coordinate(self):
        for value in ([640,20],[float('nan'),20],[True,20]):
            self.point()['xy']=value
            with self.assertRaises(ValueError):validate(self.r[0],self.p,'1')
    def test_unreviewed_submission_rejected(self):
        self.point().update(state='unreviewed',xy=None)
        with self.assertRaises(ValueError):validate(self.r[0],self.p,'1')
    def test_uncertain_owner_visible_rejected(self):
        self.r[0]['frames'][KEYS[0]]['athletes']['A']['identity']='uncertain'
        with self.assertRaises(ValueError):validate(self.r[0],self.p,'1')
    def test_expert_attestation_required(self):
        self.r[0]['expert_confirmed']=False
        with self.assertRaises(ValueError):validate(self.r[0],self.p,'1')
    def test_same_reviewer_excluded(self):
        self.r[1]['reviewer_name']=self.r[0]['reviewer_name'];self.assertIsNone(self.eval()['metrics'])
    def test_prediction_exposure_excluded(self):
        self.r[1]['prediction_exposure']='yes';self.assertIsNone(self.eval()['metrics'])
    def test_perfect_synthetic_points(self):
        s=self.eval()['metrics']['RTMO'];self.assertEqual(s['hits_at_10px'],24);self.assertEqual(s['mean_error_of_matched_points_px'],0)
    def test_visibility_disagreement_not_gt(self):
        self.point().update(state='occluded',xy=None)
        self.assertEqual(self.eval()['metrics']['RTMO']['eligible_visible_points'],23)
    def test_coordinate_disagreement_excluded(self):
        self.point()['xy'][0]+=9;self.assertEqual(self.eval()['metrics']['RTMO']['eligible_visible_points'],23)
    def test_consensus_average(self):
        self.point()['xy'][0]+=8
        self.assertEqual(references(self.p,*self.r)['frames'][KEYS[0]]['athletes']['A']['left_knee'][0],109)
    def test_unseen_points_not_gt(self):
        for r in self.r:r['frames'][KEYS[0]]['athletes']['A']['points']['left_knee'].update(state='side_uncertain',xy=None)
        self.assertEqual(self.eval()['metrics']['RTMO']['eligible_visible_points'],23)
    def test_owner_reference_unavailable_excludes_frame(self):
        for r in self.r:r['frames'][KEYS[0]]['athletes']['A']['points']['nose'].update(state='occluded',xy=None)
        self.assertEqual(self.eval()['metrics']['RTMO']['eligible_visible_points'],16)
    def test_missing_prediction_penalty(self):
        self.pred[KEYS[0]]['conditions']['RTMO']=[]
        s=self.eval()['metrics']['RTMO'];self.assertEqual(s['missing_points'],8);self.assertAlmostEqual(s['owner_conditioned_sidefree_hit_fraction_at_10px'],2/3)
    def test_failed_model_owner_mapping_keeps_denominator(self):
        self.pred[KEYS[0]]['target_noses']=[[250,80],[250,80]]
        s=self.eval()['metrics']['RTMO'];self.assertEqual(s['eligible_visible_points'],24);self.assertEqual(s['missing_points'],8);self.assertEqual(s['unmapped_candidates'],8)
    def test_swapped_target_rows_map_to_owner(self):
        for d in self.pred.values():
            d['target_noses'].reverse()
            for points in d['conditions'].values():
                for p in points:p['owner']=1-p['owner']
        self.assertEqual(self.eval()['metrics']['RTMO']['hits_at_10px'],24)
    def test_wrong_lower_owner_not_hidden(self):
        for d in self.pred.values():
            for p in d['conditions']['RTMO']:p['owner']=1-p['owner']
        s=self.eval()['metrics']['RTMO'];self.assertEqual(s['hits_at_10px'],0);self.assertEqual(s['cross_owner_near_miss_candidates'],24)
    def test_side_free_not_named(self):
        for d in self.pred.values():
            for p in d['conditions']['RTMO']:p['joint_index']={13:14,14:13,15:16,16:15}[p['joint_index']]
        s=self.eval()['metrics']['RTMO'];self.assertEqual(s['hits_at_10px'],24);self.assertLess(s['named_hits_at_10px'],24)
    def test_buctd_named_metric_unavailable(self):self.assertIsNone(self.eval()['metrics']['BUCTD_independent80']['named_hit_fraction_at_10px'])
    def test_candidates_budget(self):
        points=self.pred[KEYS[0]]['conditions']['RTMO'];points.append(copy.deepcopy(points[0]))
        with self.assertRaises(ValueError):self.eval()
    def test_bool_prediction_owner_invalid(self):
        self.pred[KEYS[0]]['conditions']['RTMO'][0]['owner']=True
        with self.assertRaises(ValueError):self.eval()
    def test_extra_not_false_positive(self):
        for r in self.r:r['frames'][KEYS[0]]['athletes']['A']['points']['left_knee'].update(state='occluded',xy=None)
        s=self.eval()['metrics']['RTMO'];self.assertEqual(s['unverified_extra_candidates'],1);self.assertNotIn('precision',s)
    def test_unknown_all_no_accuracy(self):
        for r in self.r:
            for f in r['frames'].values():
                for a in f['athletes'].values():
                    a['identity']='uncertain'
                    for p in a['points'].values():p.update(state='owner_uncertain',xy=None)
        self.assertIsNone(self.eval()['metrics'])
    def test_mapping_ambiguous(self):self.assertIsNone(owner_mapping([[110,80],[110,80]],{'A':{'nose':[100,80]},'B':{'nose':[120,80]}}))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.packet_path=self.root/'packet';self.packet_path.mkdir();(self.packet_path/'frames').mkdir()
        self.p,self.r,self.pred=fixture();self.p.pop('packet_id')
        for f in self.p['frames']:
            data=b'SYNTHETIC_QA_IMAGE';(self.packet_path/'frames'/f"{f['key']}.png").write_bytes(data);f['image_sha256']=hashlib.sha256(data).hexdigest()
        (self.packet_path/'context.mp4').write_bytes(b'SYNTHETIC_QA_VIDEO')
        self.p['context_sha256']=hashlib.sha256(b'SYNTHETIC_QA_VIDEO').hexdigest();data=canonical(self.pred)
        (self.packet_path/'predictions.json').write_bytes(data);self.p['predictions_sha256']=hashlib.sha256(data).hexdigest()
        self.p['packet_id']=packet_id(self.p);(self.packet_path/'packet.json').write_bytes(canonical(self.p))
        self.store=Store(self.packet_path,self.root/'store')
    def tearDown(self):self.tmp.cleanup()
    def test_separate_blank_heads(self):
        self.assertNotEqual(self.store.load('1')['revision'],self.store.load('2')['revision']);self.assertIsNone(self.store.evaluation()['metrics'])
    def test_save_and_reload(self):
        old=self.store.load('1');review=old['review'];review['reviewer_name']='SYNTHETIC_QA'
        result=self.store.save('1',review,old['revision']);self.assertNotEqual(result['revision'],old['revision'])
        again=Store(self.packet_path,self.root/'store');self.assertEqual(again.load('1')['review']['reviewer_name'],'SYNTHETIC_QA')
        self.assertEqual(len(list((self.root/'store'/'reviewer_1'/'revisions').glob('*.json'))),2)
    def test_optimistic_conflict(self):
        old=self.store.load('1');review=copy.deepcopy(old['review']);review['reviewer_name']='QA'
        self.store.save('1',review,old['revision'])
        with self.assertRaises(Conflict):self.store.save('1',old['review'],old['revision'])
    def test_tamper_rejected(self):
        old=self.store.load('1');path=self.root/'store'/'reviewer_1'/'revisions'/f"{old['revision']}.json";path.write_bytes(b'{}')
        with self.assertRaises(ValueError):self.store.load('1')
    def test_packet_mutation_rejected(self):
        (self.packet_path/'context.mp4').write_bytes(b'changed')
        with self.assertRaises(ValueError):Store(self.packet_path,self.root/'store')
    def test_http_access_boundaries(self):
        server=make_server(self.store,0);t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        port=server.server_port;conn=http.client.HTTPConnection('127.0.0.1',port)
        h={'X-Review-Slot':'1','X-Review-Access':self.store.access['tokens']['1']}
        def request(method,path,headers=None,body=None):
            conn.request(method,path,body=body,headers=headers or {});r=conn.getresponse();data=r.read();return r.status,data
        try:
            self.assertEqual(request('GET','/api/session')[0],403)
            status,data=request('GET','/api/session',h);self.assertEqual(status,200);d=json.loads(data)
            self.assertNotIn('target_noses',data.decode());self.assertNotIn('predictions_sha256',d['packet'])
            self.assertEqual(d['review']['reviewer_slot'],'1')
            status,data=request('GET','/api/evaluation',h);self.assertEqual(status,200)
            self.assertEqual(set(json.loads(data)),{'status','metrics','metrics_ready','clinical_warning'})
            self.assertEqual(request('GET','/api/session',{**h,'X-Review-Slot':'2'})[0],403)
            self.assertEqual(request('GET','/predictions.json')[0],404)
            self.assertEqual(request('GET','/video',{'Range':'bytes=0-4'})[0],206)
            self.assertEqual(request('GET','/video',{'Range':'bytes=99999-'})[0],416)
            self.assertEqual(request('POST','/api/save',h,'{}')[0],403)
            h.update({'Origin':f'http://127.0.0.1:{port}','X-Review-CSRF':d['csrf'],'Content-Type':'application/json'})
            body=canonical(dict(review=self.store.load('2')['review'],expected_revision=d['revision']))
            self.assertEqual(request('POST','/api/save',h,body)[0],400)
            d['review']['reviewer_name']='QA_HTTP';body=canonical(dict(review=d['review'],expected_revision=d['revision']))
            self.assertEqual(request('POST','/api/save',h,body)[0],200);self.assertEqual(request('POST','/api/save',h,body)[0],409)
        finally:conn.close();server.shutdown();server.server_close();t.join()


if __name__=='__main__':unittest.main()
