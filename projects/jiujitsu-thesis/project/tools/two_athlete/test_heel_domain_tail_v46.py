import unittest

from heel_domain_tail_v46 import configure,sample_schedule,PROTOCOL


class DomainTailTests(unittest.TestCase):
    def test_frozen_mode_has_only_head_gradients(self):
        import torch
        tail=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.BatchNorm1d(2));head=torch.nn.Linear(2,2)
        configure(tail,head,'head_only')
        self.assertFalse(any(p.requires_grad for p in tail.parameters()));self.assertTrue(all(p.requires_grad for p in head.parameters()))

    def test_tail_gradients_but_bn_statistics_frozen(self):
        import torch
        tail=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.BatchNorm1d(2));head=torch.nn.Linear(2,2)
        configure(tail,head,'tail_finetune')
        self.assertTrue(all(p.requires_grad for p in tail.parameters()));self.assertFalse(tail[1].training)
        before=tail[1].running_mean.clone();tail(torch.ones((4,2))).sum().backward()
        self.assertTrue(torch.equal(before,tail[1].running_mean));self.assertIsNotNone(tail[0].weight.grad)

    def test_paired_batch_schedule(self):
        a=sample_schedule(50,2701,0)
        self.assertEqual(a,sample_schedule(50,2701,0));self.assertEqual(len(a),100);self.assertEqual(len(a[0]),8)
        self.assertTrue(all(0<=i<50 for batch in a for i in batch))

    def test_fold_and_seed_change_sampling(self):
        self.assertNotEqual(sample_schedule(50,2701,0),sample_schedule(50,2702,0))
        self.assertNotEqual(sample_schedule(50,2701,0),sample_schedule(50,2701,1))

    def test_unknown_mode_and_empty_training_rejected(self):
        with self.assertRaises(ValueError):sample_schedule(0,2701,0)
        with self.assertRaises(ValueError):configure(None,None,'invalid')

    def test_no_clinical_or_independent_claim(self):
        self.assertFalse(PROTOCOL['promoted_model']);self.assertFalse(PROTOCOL['independent_test'])
        self.assertTrue(PROTOCOL['batchnorm_statistics_frozen']);self.assertTrue(PROTOCOL['stem_frozen'])


if __name__=='__main__':unittest.main()
