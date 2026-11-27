"""Frame scope, strict compatibility and frozen-feature head checks."""
import unittest
import numpy as np
from heel_videomae_prepare_v54 import order,frame_tasks,VARIANTS,MODEL_SHA,REVISION
from heel_videomae_checkpoint_v54 import bias_names
from heel_videomae_compare_v54 import fit,PROTOCOL


def state():
    return {f'videomae.encoder.layer.{i}.attention.attention.{k}':np.arange(4,dtype=np.float32)
        for i in range(2) for k in ('q_bias','v_bias')}


def tasks_fixture():
    rows=[dict(image=f'frame_{i}.jpg',image_sha256=str(i)) for i in range(16)]
    unit=dict(reference_set='v50',key='clip_0',source_group='group',clip='clip',frame_rows=list(range(16)),center_frame_row=8)
    return [unit],{'v50':rows}


class VideoMAETest(unittest.TestCase):
    def test_ordered_keeps_all_frames(self):
        self.assertEqual(order(VARIANTS[0]),list(range(16)))

    def test_static_keeps_only_center(self):
        self.assertEqual(order(VARIANTS[1]),[8]*16)

    def test_unknown_order_rejected(self):
        with self.assertRaises(ValueError):order('reversed')

    def test_frame_tasks_exact_mapping(self):
        u,r=tasks_fixture();t=frame_tasks(u,r)[0]
        self.assertEqual(t['index'],0);self.assertEqual(t['frames'][8],r['v50'][8]);self.assertEqual(t['key'],'v50_clip_0')

    def test_selection_not_affected_by_labels(self):
        u,r=tasks_fixture();before=frame_tasks(u,r);u[0]['human_label']='heel_control_visible'
        self.assertEqual(before,frame_tasks(u,r));u[0]['human_label']='other_or_none';self.assertEqual(before,frame_tasks(u,r))

    def test_short_window_rejected(self):
        u,r=tasks_fixture();u[0]['frame_rows']=[0]
        with self.assertRaises(ValueError):frame_tasks(u,r)

    def test_wrong_center_rejected(self):
        u,r=tasks_fixture();u[0]['center_frame_row']=7
        with self.assertRaises(ValueError):frame_tasks(u,r)

    def test_duplicate_task_key_rejected(self):
        u,r=tasks_fixture()
        with self.assertRaises(ValueError):frame_tasks(u*2,r)

    def test_mapping_preserves_objects_and_count(self):
        s=state();a,m=bias_names(s,layers=2,hidden=4)
        self.assertEqual(len(a),len(s));self.assertEqual(len(m),4)
        for old,new in m.items():self.assertIs(a[new],s[old]);self.assertIn(old,s);self.assertNotIn(old,a)

    def test_bias_missing_rejected(self):
        s=state();s.pop(next(iter(s)))
        with self.assertRaises(ValueError):bias_names(s,layers=2,hidden=4)

    def test_bias_wrong_shape_rejected(self):
        s=state();s[next(iter(s))]=np.zeros(3)
        with self.assertRaises(ValueError):bias_names(s,layers=2,hidden=4)

    def test_bias_collision_rejected(self):
        s=state();s['videomae.encoder.layer.0.attention.attention.query.bias']=np.zeros(4)
        with self.assertRaises(ValueError):bias_names(s,layers=2,hidden=4)

    def test_unexpected_bias_layer_rejected(self):
        s=state();s['videomae.encoder.layer.2.attention.attention.q_bias']=np.zeros(4)
        with self.assertRaises(ValueError):bias_names(s,layers=2,hidden=4)

    def test_other_state_keys_left_for_strict_loader(self):
        s=state();s['other.weight']=np.zeros((4,4));a,_=bias_names(s,layers=2,hidden=4)
        self.assertIs(a['other.weight'],s['other.weight'])

    def test_explicit_bias_matches_linear_bias(self):
        import torch
        x=torch.arange(8,dtype=torch.float32).reshape(2,4);m=torch.nn.Linear(4,4)
        expected=torch.nn.functional.linear(x,m.weight,m.bias)
        self.assertTrue(torch.equal(expected,m(x)))

    def test_fit_supports_768_and_replays(self):
        from heel_source_ablation_v52 import forward
        rng=np.random.default_rng(54);x=rng.normal(size=(4,768)).astype(np.float32);y=np.array([0,1,0,1]);a=fit(x,y,x,2701)
        self.assertEqual(a['weight'].shape,(2,768));self.assertEqual(a['steps'],100)
        self.assertTrue(np.array_equal(a['logits'],forward(x,a['weight'],a['bias'])))

    def test_fit_held_features_not_training(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(4,768)).astype(np.float32);y=np.array([0,1,0,1])
        a=fit(x,y,x[:2],1);b=fit(x,y,x[2:],1)
        self.assertTrue(np.array_equal(a['weight'],b['weight']));self.assertTrue(np.array_equal(a['bias'],b['bias']))

    def test_fit_bad_width_and_nonfinite_rejected(self):
        y=np.array([0,1]);x=np.zeros((2,767),np.float32)
        with self.assertRaises(ValueError):fit(x,y,x,1)
        x=np.zeros((2,768),np.float32);x[0,0]=np.nan
        with self.assertRaises(ValueError):fit(x,y,x,1)

    def test_capacity_and_no_promotion_disclosed(self):
        self.assertEqual(PROTOCOL['parameters']['videomae_ordered'],1538)
        self.assertTrue(PROTOCOL['capacity_difference_disclosed']);self.assertTrue(PROTOCOL['offline_future_context'])
        self.assertFalse(PROTOCOL['independent_test']);self.assertFalse(PROTOCOL['threshold_tuning'])
        self.assertFalse(PROTOCOL['production_model_modified'])

    def test_pinned_weight_and_revision_are_full_digests(self):
        self.assertEqual(len(MODEL_SHA),64);self.assertEqual(len(REVISION),40)
        self.assertEqual(int(MODEL_SHA,16).bit_length()>0,True)


if __name__=='__main__':unittest.main()
