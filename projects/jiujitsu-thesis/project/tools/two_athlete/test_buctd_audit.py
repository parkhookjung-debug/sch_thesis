import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from recovery_probe import atomic_json, digest
from buctd_audit import verified_rows, verify_prediction, summarize
from buctd_experiment import diagnosis
from test_buctd_core import task


def example():
    t=task()
    t['clip']='gym_seated'
    inputs=(np.zeros((2,6,3,3),np.float32),)
    hashes=lambda a:[hashlib.sha256(x.tobytes()).hexdigest() for x in a]
    xy=np.full((2,17,2),100.)
    valid=np.ones((2,17),bool)
    pred=dict(xy=xy.tolist(),heatmap_peak=np.ones((2,17)).tolist(),
        heatmap_peak_is_probability=False,model_forwards=2,model_seconds=.1,
        condition_xy=xy.tolist(),condition_valid=valid.tolist(),
        rgb_tensor_sha256=hashes(inputs[0][:,:3]),condition_tensor_sha256=hashes(inputs[0][:,3:]),
        input_sha256=hashes(inputs[0]),identity_verified=False,measurement_eligible=False,
        independent_accuracy=None,risk_warning=None)
    pred['diagnostics']=diagnosis(pred,t)
    return pred,t,xy,valid,inputs


class AuditTests(unittest.TestCase):
    def test_accepts_reproducible_inputs(self):
        verify_prediction(*example())

    def test_rejects_complete_input_hash_change(self):
        p,t,xy,v,inputs=example()
        p['input_sha256'][0]='bad'
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_rejects_condition_selection_change(self):
        p,t,xy,v,inputs=example()
        p['condition_valid'][0][13]=False
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_rejects_risk_promotion(self):
        p,t,xy,v,inputs=example()
        p['risk_warning']='safe'
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_rejects_identity_promotion(self):
        p,t,xy,v,inputs=example()
        p['identity_verified']=True
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_rejects_peak_probability_claim(self):
        p,t,xy,v,inputs=example()
        p['heatmap_peak_is_probability']=True
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_rejects_changed_diagnostics(self):
        p,t,xy,v,inputs=example()
        p['diagnostics']['own_upper_preference']=100
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_rejects_nonfinite_pose(self):
        p,t,xy,v,inputs=example()
        p['xy'][0][13][0]=float('nan')
        with self.assertRaises(ValueError):
            verify_prediction(p,t,xy,v,inputs)

    def test_summary_keeps_accuracy_null(self):
        p,t,*_=example()
        before=copy.deepcopy(p)
        result=summarize([p]*19,[t]*19,'gym_seated')
        self.assertEqual(result['lower_coordinates'],152)
        self.assertEqual(result['knee_near_predicted_head'],76)
        self.assertIsNone(result['independent_accuracy'])
        self.assertEqual(p,before)

    def test_summary_rejects_incomplete_sample(self):
        p,t,*_=example()
        with self.assertRaises(ValueError):
            summarize([p],[t],'gym_seated')

    def test_incomplete_prefix_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            f=Path(name)
            atomic_json(f/'checkpoint.json',dict(status='complete',completed=[0],files={}))
            with self.assertRaises(ValueError):
                verified_rows(f)

    def test_changed_result_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            f=Path(name)
            atomic_json(f/'frame_000.json',dict(x=1))
            atomic_json(f/'checkpoint.json',dict(status='complete',completed=list(range(42)),
                files={'frame_000.json':digest(f/'frame_000.json')}))
            atomic_json(f/'frame_000.json',dict(x=2))
            with self.assertRaises(ValueError):
                verified_rows(f)


if __name__=='__main__':
    unittest.main()
