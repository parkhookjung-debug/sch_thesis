import unittest
import numpy as np
import torch
from paired_decoder_v1 import PairDecoder,align_peers,alignment,image_geometry
from paired_decoder_experiment_v1 import gpu


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def setUp(self):
        self.f=torch.arange(72).float().reshape(1,1,1,72).expand(2,48,96,72).clone()
        self.g=np.stack((np.eye(3),np.eye(3)))

    def test_common_crop_is_exact_not_interpolated(self):
        p,m=align_peers(self.f,self.g)
        self.assertTrue(torch.equal(p,self.f.flip(0)));self.assertTrue(m.all())

    def test_translation_samples_same_physical_position(self):
        self.g[1,0,2]=1
        p,m=align_peers(self.f,self.g)
        self.assertFalse(m[0,:,:,0].any());self.assertFalse(m[1,:,:,-1].any())
        self.assertTrue(torch.allclose(p[0,:,: ,1:],self.f[1,:,:,:-1],atol=1e-5,rtol=0))
        self.assertTrue(torch.allclose(p[1,:,:,:-1],self.f[0,:,:,1:],atol=1e-5,rtol=0))

    def test_scale_resampling(self):
        self.g[1,0,0]=2;self.g[1,1,1]=2
        p,m=align_peers(self.f,self.g)
        self.assertTrue(torch.allclose(p[0],self.f[1]/2,atol=1e-5,rtol=0));self.assertTrue(m[0].all())

    def test_disjoint_crop_is_no_evidence_not_boundary_clamp(self):
        self.g[1,0,2]=200
        p,m=align_peers(self.f+1,self.g)
        self.assertFalse(m.any());self.assertFalse(p.any())

    def test_owner_order_equivariant(self):
        self.g[1,0,2]=3
        p,m=align_peers(self.f,self.g);q,n=align_peers(self.f.flip(0),self.g[::-1].copy())
        self.assertTrue(torch.equal(q,p.flip(0)));self.assertTrue(torch.equal(n,m.flip(0)))

    def test_singular_rejected(self):
        self.g[0,0,0]=0
        with self.assertRaises(ValueError):alignment(self.g)

    def test_nonaffine_rejected(self):
        self.g[0,2,0]=.2
        with self.assertRaises(ValueError):alignment(self.g)

    def test_nonfinite_geometry_rejected(self):
        self.g[0,0,0]=np.nan
        with self.assertRaises(ValueError):alignment(self.g)

    def test_nonfinite_features_rejected(self):
        self.f[0,0,0,0]=float('inf')
        with self.assertRaises(ValueError):align_peers(self.f,self.g)

    def test_wrong_features_rejected(self):
        with self.assertRaises(ValueError):align_peers(self.f[0],self.g)

    def test_flip_is_reflected_crop_pixel_not_global_owner_swap(self):
        class Transforms:
            @staticmethod
            def get_affine_transform(c,s,r,size):return np.array([[1,0,-c[0]],[0,1,-c[1]]],float)
        c=np.array([[10,20],[30,40]]);s=np.ones((2,2))
        normal=image_geometry(c,s,Transforms);flipped=image_geometry(c,s,Transforms,True)
        p=np.array([3,4,1.]);self.assertEqual((normal[0]@p)[0],22)
        self.assertEqual((flipped[0]@p)[0],285);self.assertEqual((flipped[0]@p)[1],36)

    def test_bad_scale_rejected(self):
        with self.assertRaises(ValueError):image_geometry(np.zeros((2,2)),np.zeros((2,2)),None)


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def setUp(self):
        torch.manual_seed(7)
        self.old={'0.weight':torch.randn(32,48,3,3)*.001,'0.bias':torch.ones(32)*.1,
            '2.weight':torch.ones(2,32,1,1)*.01,'2.bias':torch.zeros(2)}
        self.own=torch.ones(2,48,96,72);self.peer=self.own*2
        self.mask=torch.ones(2,1,96,72);self.base=torch.zeros(2,2,96,72)

    def model(self,arm,active=False):
        m=PairDecoder(arm,self.old)
        if active:
            with torch.no_grad():m.adapter[0].weight[:,48:96]=.001
        return m

    def test_capacity_and_initial_weights_equal(self):
        a=self.model('independent');b=self.model('paired')
        self.assertEqual(sum(p.numel() for p in a.parameters()),28034)
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))

    def test_initial_predictions_equal(self):
        with torch.no_grad():
            a=self.model('independent')(self.own,self.peer,self.mask,self.base)
            b=self.model('paired')(self.own,self.peer,self.mask,self.base)
        self.assertTrue(torch.equal(a,b))

    def test_control_cannot_use_other_appearance(self):
        m=self.model('independent',True)
        with torch.no_grad():
            a=m(self.own,self.peer,self.mask,self.base);b=m(self.own,self.peer*3,self.mask,self.base)
        self.assertTrue(torch.equal(a,b))

    def test_paired_can_use_other_appearance(self):
        m=self.model('paired',True)
        with torch.no_grad():
            a=m(self.own,self.peer,self.mask,self.base);b=m(self.own,self.peer*3,self.mask,self.base)
        self.assertFalse(torch.equal(a,b))

    def test_invalid_peer_coverage_is_ignored(self):
        m=self.model('paired',True);self.mask.zero_()
        with torch.no_grad():
            a=m(self.own,self.peer,self.mask,self.base);b=m(self.own,self.peer*100,self.mask,self.base)
        self.assertTrue(torch.equal(a,b))

    def test_peer_weights_receive_gradient_at_zero_initialization(self):
        m=self.model('paired');m(self.own,self.peer,self.mask,self.base).mean().backward()
        self.assertGreater(float(m.adapter[0].weight.grad[:,48:96].norm()),0)

    def test_shared_decoder_owner_permutation_equivariant(self):
        m=self.model('paired',True);self.own[1]*=3
        with torch.no_grad():
            a=m(self.own,self.peer,self.mask,self.base)
            b=m(self.own.flip(0),self.peer.flip(0),self.mask.flip(0),self.base.flip(0))
        self.assertTrue(torch.equal(a.flip(0),b))

    def test_inputs_not_mutated(self):
        before=[x.clone() for x in (self.own,self.peer,self.mask,self.base)]
        with torch.no_grad():self.model('paired',True)(self.own,self.peer,self.mask,self.base)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(before,(self.own,self.peer,self.mask,self.base))))

    def test_nonbinary_coverage_rejected(self):
        self.mask[0,0,0,0]=.5
        with self.assertRaises(ValueError):self.model('paired')(self.own,self.peer,self.mask,self.base)

    def test_wrong_batch_rejected(self):
        with self.assertRaises(ValueError):self.model('paired')(self.own[:1],self.peer,self.mask,self.base)

    def test_nonfinite_peer_rejected_even_control(self):
        self.peer[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):self.model('independent')(self.own,self.peer,self.mask,self.base)

    def test_invalid_arm_rejected(self):
        with self.assertRaises(ValueError):PairDecoder('best')

    def test_development_blocked_from_optimization(self):
        with self.assertRaises(ValueError):gpu(dict(role='development_only',weak_train_only=False,independent_ground_truth=False))

    def test_AI_labels_cannot_be_promoted_to_GT(self):
        with self.assertRaises(ValueError):gpu(dict(role='licensed_AI_weak_train',weak_train_only=True,independent_ground_truth=True))


if __name__=='__main__':unittest.main()
