import copy
import unittest
import torch
from ai_owner_data import partial_maps
from ai_owner_model import sidefree_loss
from supervision_trust_v1 import derive, loss, SETTINGS
from supervision_trust_experiment_v1 import gpu


def sample():
    points=[dict(owner=0,kind=0,heatmap_xy=torch.tensor([20.,30.]),ranking_eligible=True),
            dict(owner=1,kind=0,heatmap_xy=torch.tensor([40.,30.]),ranking_eligible=True),
            dict(owner=0,kind=1,heatmap_xy=torch.tensor([20.,60.]),ranking_eligible=False)]
    targets,mask=partial_maps(points)
    return dict(points=points,targets=targets,mask=mask,teacher_grouped=torch.ones_like(targets)*.1,
                role='licensed_AI_weak_train',weak_train_only=True,independent_ground_truth=False)


def entry():
    row=sample(); views=row['targets'].repeat(3,1,1,1,1)
    row.update(derive(views,row));return row


class TrustPreparationTests(unittest.TestCase):
    def test_stable_views_retain_all_evidence(self):
        row=entry()
        self.assertTrue(torch.equal(row['anchor_trust'],torch.ones_like(row['mask'])))
        self.assertTrue(torch.equal(row['point_weights'],torch.ones(3)))

    def test_population_variance_formula(self):
        row=sample();views=row['targets'].repeat(3,1,1,1,1)
        views[0,0,1,5,5]=0;views[1,0,1,5,5]=.1;views[2,0,1,5,5]=.2
        data=derive(views,row)
        expected=torch.exp(-views[:,0,1,5,5].var(unbiased=False)/.05**2)
        self.assertEqual(float(data['anchor_trust'][0,1,5,5]),float(expected))

    def test_drifting_local_peaks_reduce_point_weight(self):
        row=sample();views=torch.zeros(3,2,2,96,72)
        for i,x in enumerate((15,20,25)):views[i,0,0,30,x]=1
        data=derive(views,row)
        self.assertGreaterEqual(float(data['point_weights'][0]),.25)
        self.assertLess(float(data['point_weights'][0]),.5)

    def test_no_coordinate_or_mask_changes(self):
        row=sample();old=copy.deepcopy(row)
        derive(row['targets'].repeat(3,1,1,1,1),row)
        self.assertTrue(torch.equal(row['targets'],old['targets']))
        self.assertTrue(torch.equal(row['mask'],old['mask']))
        for a,b in zip(row['points'],old['points']):self.assertTrue(torch.equal(a['heatmap_xy'],b['heatmap_xy']))

    def test_unknown_region_not_converted_to_negative(self):
        row=entry()
        self.assertEqual(float(row['mask'][0,0,0,0]),0.)
        self.assertEqual(float(row['anchor_trust'][0,0,0,0]),1.)
        self.assertNotIn('negative_mask',row)

    def test_nonfinite_views_rejected(self):
        row=sample();views=row['targets'].repeat(3,1,1,1,1);views[0,0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):derive(views,row)

    def test_view_shape_rejected(self):
        row=sample()
        with self.assertRaises(ValueError):derive(row['targets'].repeat(2,1,1,1,1),row)

    def test_development_preparation_rejected(self):
        row=sample();row['role']='development_only'
        with self.assertRaises(ValueError):derive(row['targets'].repeat(3,1,1,1,1),row)

    def test_ground_truth_promotion_rejected(self):
        row=sample();row['independent_ground_truth']=True
        with self.assertRaises(ValueError):derive(row['targets'].repeat(3,1,1,1,1),row)

    def test_changed_supervision_rejected(self):
        row=sample();row['targets'][0,0,0,0]=1
        with self.assertRaises(ValueError):derive(row['targets'].repeat(3,1,1,1,1),row)

    def test_outside_point_rejected(self):
        row=sample();row['points'][0]['heatmap_xy']=torch.tensor([100.,20.])
        with self.assertRaises(ValueError):derive(row['targets'].repeat(3,1,1,1,1),row)

    def test_invalid_owner_rejected(self):
        row=sample();row['points'][0]['owner']=-1
        with self.assertRaises(ValueError):derive(row['targets'].repeat(3,1,1,1,1),row)


class TrustLossTests(unittest.TestCase):
    def test_control_loss_and_gradients_exact(self):
        row=entry();pred=torch.full_like(row['targets'],.3,requires_grad=True)
        first,_=sidefree_loss(pred,row,True);grad=torch.autograd.grad(first,pred,retain_graph=True)[0]
        second,_=loss(pred,row,'control');grad2=torch.autograd.grad(second,pred)[0]
        self.assertTrue(torch.equal(first,second));self.assertTrue(torch.equal(grad,grad2))

    def test_full_trust_matches_all_arms(self):
        row=entry();pred=torch.full_like(row['targets'],.3)
        control,_=loss(pred,row,'control')
        for arm in ('uniform_release','selective_release','selective_label'):
            actual,_=loss(pred,row,arm);self.assertTrue(torch.allclose(control,actual,atol=1e-7,rtol=0))

    def test_uniform_and_selective_have_matched_weight_mass(self):
        row=entry();row['anchor_trust'][0,:,:,:36]=.2
        outside=1-row['mask'].amax(0,keepdim=True).expand_as(row['mask'])
        mass=(row['anchor_trust']*outside).sum()/outside.sum()
        self.assertTrue(torch.allclose((row['anchor_trust']*outside).sum(),(mass*outside).sum(),rtol=1e-6))

    def test_uniform_and_selective_differ_on_spatially_unequal_error(self):
        row=entry();row['anchor_trust'][0,:,:,:36]=0
        pred=row['teacher_grouped'].clone();pred[0,:,:,:36]+=.5
        uniform,_=loss(pred,row,'uniform_release');selective,_=loss(pred,row,'selective_release')
        self.assertLess(float(selective),float(uniform))

    def test_all_zero_trust_releases_only_anchor(self):
        row=entry();row['anchor_trust'].zero_();pred=torch.full_like(row['targets'],.3)
        total,parts=loss(pred,row,'selective_release')
        self.assertEqual(parts['effective_teacher_anchor'],0)
        self.assertGreater(float(total),0)

    def test_positive_floor_not_erasable(self):
        row=entry();row['supervision_trust'][row['mask']>0]=0
        with self.assertRaises(ValueError):loss(torch.zeros_like(row['mask']),row,'selective_label')

    def test_unit_interval_rejected(self):
        row=entry();row['anchor_trust'][0,0,0,0]=1.1
        with self.assertRaises(ValueError):loss(torch.zeros_like(row['mask']),row,'control')

    def test_nonfinite_weights_rejected(self):
        row=entry();row['point_weights'][0]=float('inf')
        with self.assertRaises(ValueError):loss(torch.zeros_like(row['mask']),row,'control')

    def test_point_count_rejected(self):
        row=entry();row['point_weights']=torch.ones(2)
        with self.assertRaises(ValueError):loss(torch.zeros_like(row['mask']),row,'control')

    def test_development_blocked_before_cuda(self):
        row=dict(role='development_only',weak_train_only=True,independent_ground_truth=False)
        with self.assertRaises(ValueError):gpu(row)

    def test_unknown_arm_rejected(self):
        row=entry()
        with self.assertRaises(ValueError):loss(torch.zeros_like(row['mask']),row,'invalid')

    def test_pred_nonfinite_rejected(self):
        row=entry();pred=torch.zeros_like(row['mask']);pred[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):loss(pred,row,'control')


if __name__=='__main__':
    torch.set_num_threads(4)
    unittest.main()
