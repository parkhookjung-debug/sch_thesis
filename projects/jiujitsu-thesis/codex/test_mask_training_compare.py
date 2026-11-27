import copy
import unittest
from mask_training_compare import check_pair


class PairedTests(unittest.TestCase):
    def pair(self):
        a=dict(total_steps=80,settings={'seed':921},model_sha256='model',review_sha256='review',
               sample_ids=['a','b'],reference_cache_sha256='cache',input_condition='no_mask',mask_packet_sha256=None)
        b=dict(a,input_condition='mask_alpha_0.25',mask_packet_sha256='mask')
        return a,b

    def test_matched(self):
        check_pair(*self.pair())

    def test_mismatches(self):
        for key in ('total_steps','settings','model_sha256','review_sha256','sample_ids','reference_cache_sha256'):
            a,b=self.pair()
            b[key]='changed'
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_pair(a,b)

    def test_wrong_arm(self):
        a,b=self.pair()
        b['input_condition']='no_mask'
        with self.assertRaises(ValueError):
            check_pair(a,b)

    def test_control_mask_rejected(self):
        a,b=self.pair()
        a['mask_packet_sha256']='mask'
        with self.assertRaises(ValueError):
            check_pair(a,b)


if __name__=='__main__':
    unittest.main()
