"""Focused split, provenance, resume and exact-forward checks."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from heel_source_ablation_v52 import schedule, forward, validate_job, CONDITIONS, PROTOCOL
from heel_setup_geometry_probe_v1 import write,sha
from heel_hook_rgb_probe_v1 import save_array


def fixture():
    rows=[];y=[]
    for group,cohort in [('a','old216'),('b','old216'),('c','new350'),('d','new350')]:
        for label in (0,1):
            rows.append(dict(source_group=group,cohort=cohort,domain='BJJ' if cohort=='old216' else 'BJJ_candidate_unconfirmed',
                reference_set=cohort,key=f'{group}{label}'))
            y.append(label)
    return rows,np.array(y,dtype=np.int64)


class SourceAblationTest(unittest.TestCase):
    def test_whole_group_excluded(self):
        u,y=fixture()
        for f in schedule(u,y):
            for rows in f['training'].values():
                self.assertFalse(set(rows)&set(f['held']))
                self.assertTrue(all(u[i]['source_group']!=f['group'] for i in rows))

    def test_old_only_never_has_new(self):
        u,y=fixture()
        for f in schedule(u,y):
            self.assertTrue(all(u[i]['cohort']=='old216' for i in f['training']['old_only']))

    def test_added_contains_nonheld_new(self):
        u,y=fixture()
        for f in schedule(u,y):
            self.assertTrue(any(u[i]['cohort']=='new350' for i in f['training'][CONDITIONS[1]]))

    def test_new_only_held_baselines_share_train_rows(self):
        u,y=fixture();folds=[f for f in schedule(u,y) if f['group'] in ('c','d')]
        self.assertEqual(folds[0]['training']['old_only'],folds[1]['training']['old_only'])

    def test_unknown_not_trained(self):
        u,y=fixture();u.append(dict(u[-1],key='unknown'));y=np.append(y,-100)
        for f in schedule(u,y):
            self.assertTrue(all(y[i]>=0 for rows in f['training'].values() for i in rows))

    def test_provisional_not_promoted(self):
        u,y=fixture();u[-1]['domain']='BJJ'
        with self.assertRaises(ValueError):schedule(u,y)

    def test_aux_rejected(self):
        u,y=fixture();u[-1]['domain']='Sambo_auxiliary'
        with self.assertRaises(ValueError):schedule(u,y)

    def test_duplicate_rejected(self):
        u,y=fixture();u[-1]['key']=u[-2]['key']
        with self.assertRaises(ValueError):schedule(u,y)

    def test_invalid_targets_rejected(self):
        u,y=fixture();y[-1]=2
        with self.assertRaises(ValueError):schedule(u,y)

    def test_float_targets_rejected(self):
        u,y=fixture()
        with self.assertRaises(ValueError):schedule(u,y.astype(float))

    def test_missing_class_rejected(self):
        u,y=fixture();y[:4]=0
        with self.assertRaises(ValueError):schedule(u,y)

    def test_cross_cohort_alias_rejected(self):
        u,y=fixture();u[-1]['source_group']='a'
        with self.assertRaises(ValueError):schedule(u,y)

    def test_forward_is_stable(self):
        import torch
        rng=np.random.default_rng(4);x=rng.normal(size=(7,512)).astype(np.float32)
        w=rng.normal(size=(2,512)).astype(np.float32);b=np.zeros(2,np.float32)
        a=forward(x,w,b);torch.set_num_threads(2)
        self.assertTrue(np.array_equal(a,forward(x,w,b)))

    def test_checkpoint_mapping_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);job=out/'job';job.mkdir();plan=out/'plan.json';write(plan,{'test':True})
            save_array(job/'predictions.npy',np.zeros(2,np.int64))
            write(job/'receipt.json',dict(plan_sha256=sha(plan),train_indices=[0,1],held_indices=[2,3],
                arrays={'predictions.npy':sha(job/'predictions.npy')}))
            validate_job(job,plan,[0,1],[2,3])
            with self.assertRaises(ValueError):validate_job(job,plan,[1,0],[2,3])
            (job/'predictions.npy').write_bytes(b'bad')
            with self.assertRaises(ValueError):validate_job(job,plan,[0,1],[2,3])

    def test_protocol_not_clinical_or_promoted(self):
        self.assertFalse(PROTOCOL['independent_test']);self.assertFalse(PROTOCOL['production_model_modified'])
        self.assertIsNone(PROTOCOL['clinical_results']);self.assertFalse(PROTOCOL['threshold_tuning'])


if __name__=='__main__':unittest.main()
