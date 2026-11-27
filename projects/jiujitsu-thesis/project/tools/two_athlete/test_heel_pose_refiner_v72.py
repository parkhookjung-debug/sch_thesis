import copy
import unittest
import numpy as np
import torch
from heel_pose_refiner_v72 import (SIZE, LOWER, GRID, validate_pose, corrupt, heatmaps,
                                  example, PoseRefiner, coordinates, loss, metrics)
from heel_pose_refiner_data_v72 import validate_split, photo_group


def fixture():
    xy = np.array([[[40+j*5, 20+j*7] for j in range(17)],
                   [[210+j*3, 24+j*6] for j in range(17)]], np.float32)
    return np.full((192, 320, 3), 100, np.uint8), xy, np.ones((2, 17), bool)


class RefinerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_good_keeps_input(self):
        _, xy, valid = fixture(); out, mask, _ = corrupt(xy, valid, 1, 'good')
        np.testing.assert_array_equal(out, xy); np.testing.assert_array_equal(mask, valid)

    def test_swap_changes_owner(self):
        _, xy, valid = fixture(); out, _, _ = corrupt(xy, valid, 1, 'swap')
        np.testing.assert_array_equal(out[0, LOWER], xy[1, LOWER])

    def test_inversion_changes_side(self):
        _, xy, valid = fixture(); out, _, _ = corrupt(xy, valid, 1, 'inversion')
        np.testing.assert_array_equal(out[:, 13], xy[:, 14])

    def test_missing_has_no_input_map(self):
        rgb, xy, valid = fixture(); item = example(rgb, xy, valid, 1, 'miss')
        self.assertFalse(item['baseline_available'].any()); self.assertEqual(item['prior'].count_nonzero(), 0)
        self.assertEqual(item['target'].shape, (8, 48, 80))

    def test_upper_unchanged_and_no_inplace(self):
        _, xy, valid = fixture(); frozen = xy.copy(); out, _, _ = corrupt(xy, valid, 1)
        np.testing.assert_array_equal(out[:, :13], xy[:, :13]); np.testing.assert_array_equal(xy, frozen)

    def test_corruption_deterministic(self):
        _, xy, valid = fixture()
        for a, b in zip(corrupt(xy, valid, 100), corrupt(xy, valid, 100)):
            np.testing.assert_array_equal(a, b)

    def test_bad_mode_rejected(self):
        _, xy, valid = fixture()
        with self.assertRaises(ValueError): corrupt(xy, valid, 1, 'real_RTMW')

    def test_nonfinite_rejected(self):
        _, xy, valid = fixture(); xy[0, 0, 0] = float('nan')
        with self.assertRaises(ValueError): validate_pose(xy, valid)

    def test_unlabeled_lower_rejected_not_negative(self):
        _, xy, valid = fixture(); valid[0, 13] = False
        with self.assertRaises(ValueError): validate_pose(xy, valid)

    def test_invalid_heatmap_mask(self):
        with self.assertRaises(ValueError): heatmaps(np.zeros((2, 2)), np.zeros(3), 1)

    def test_rgb_contract(self):
        rgb, xy, valid = fixture()
        with self.assertRaises(ValueError): example(rgb.astype(float), xy, valid, 1)

    def test_loss_backward_and_fixed_output(self):
        rgb, xy, valid = fixture(); item = example(rgb, xy, valid, 1, 'swap')
        model = PoseRefiner(); b = {k:item[k][None] for k in ('x','prior','target','xy')}
        value, _ = loss(model, b); value.backward()
        self.assertTrue(torch.isfinite(value)); self.assertGreater(model.head.weight.grad.abs().sum(), 0)
        self.assertEqual(coordinates(model(b['x'], b['prior'])).shape, (1, 8, 2))

    def test_flat_coordinates_pixel_centers(self):
        actual = coordinates(torch.zeros(1, 8, 48, 80)).numpy()
        np.testing.assert_allclose(actual[0], np.tile([159.5, 95.5], (8, 1)), atol=1e-4)

    def test_forward_shape_contract(self):
        with self.assertRaises(ValueError): PoseRefiner()(torch.zeros(1, 3, 48, 80), torch.zeros(1, 8, 48, 80))

    def test_missing_stays_in_denominator(self):
        target = np.zeros((8, 2)); r = metrics(target, target, np.zeros(8, bool), target, np.ones(8))
        self.assertEqual(r['reference_points'], 8); self.assertEqual(r['baseline_hits'], 0)
        self.assertEqual(r['recovered'], 8); self.assertEqual(r['net_hits'], 8)

    def test_recovery_harm_separate(self):
        target = np.zeros((8, 2)); baseline = target.copy(); baseline[:2] = 5
        refined = target.copy(); refined[2:5] = 5
        r = metrics(target, baseline, np.ones(8, bool), refined, np.ones(8))
        self.assertEqual((r['recovered'], r['damaged'], r['net_hits']), (2, 3, -1))

    def test_nonfinite_metrics_rejected(self):
        with self.assertRaises(ValueError): metrics(np.zeros((8, 2)), np.zeros((8, 2)), np.ones(8, bool), np.full((8, 2), np.inf), np.ones(8))

    def test_duplicate_group_rejected(self):
        rows = [dict(image=dict(id=1), group='photo:1', split='train'),
                dict(image=dict(id=2), group='photo:1', split='validation')]
        with self.assertRaises(ValueError): validate_split(rows)

    def test_unknown_split_rejected(self):
        with self.assertRaises(ValueError): validate_split([dict(image=dict(id=1), group='photo:1', split='test')])

    def test_photo_group_ignores_resolution_suffix(self):
        self.assertEqual(photo_group(dict(flickr_url='http://farm1.staticflickr.com/11/123456_aaaa_z.jpg')), 'flickr:123456')

    def test_duplicate_image_rejected(self):
        with self.assertRaises(ValueError): validate_split([
            dict(image=dict(id=1), group='a', split='train'), dict(image=dict(id=1), group='b', split='validation')])

    def test_invalid_photo_group(self):
        with self.assertRaises(ValueError): photo_group(dict(flickr_url='https://example.org/no_photo.jpg'))

    def test_radius_must_be_positive(self):
        with self.assertRaises(ValueError): metrics(np.zeros((8, 2)), np.zeros((8, 2)), np.ones(8, bool), np.zeros((8, 2)), np.zeros(8))

    def test_known_pixel_boundary_transform(self):
        _, xy, valid = fixture(); xy[0, 13, 0] = -.25
        validate_pose(xy, valid)

    def test_target_probability_normalized(self):
        rgb, xy, valid = fixture(); item = example(rgb, xy, valid, 1)
        torch.testing.assert_close(item['target'].sum((-1, -2)), torch.ones(8))

    def test_two_people_condition_channels(self):
        rgb, xy, valid = fixture(); item = example(rgb, xy, valid, 1, 'swap')
        noisy, mask, _ = corrupt(xy, valid, 1, 'swap')
        expected = heatmaps(noisy, mask, 6.).reshape(34, 48, 80)
        np.testing.assert_array_equal(item['x'][3:].numpy(), expected)

    def test_data_selection_before_model(self):
        from heel_pose_refiner_data_v72 import select
        from lower_aux_data_v25 import KEYPOINTS
        _, xy, _ = fixture(); poses = np.concatenate((xy, np.full((2, 17, 1), 2)), -1).astype(int)
        data = dict(categories=[dict(id=1,keypoints=list(KEYPOINTS))], licenses=[
            dict(id=4,url='http://creativecommons.org/licenses/by/2.0/'),
            dict(id=5,url='http://creativecommons.org/licenses/by-sa/2.0/')], images=[], annotations=[])
        for i in range(48):
            data['images'].append(dict(id=i,width=320,height=192,license=4,
                                      flickr_url=f'http://farm1.staticflickr.com/1/{1000+i}_hash.jpg'))
            for owner in range(2):
                box = [10+owner*20,10,130,150] if i < 24 else [owner*180,10,120,150]
                data['annotations'].append(dict(id=2*i+owner,image_id=i,category_id=1,iscrowd=0,
                                               keypoints=poses[owner].reshape(-1).tolist(),bbox=box))
        chosen = select(data)['selected']
        self.assertEqual(sum(r['split']=='train' for r in chosen), 32)
        self.assertEqual(sum(r['split']=='validation' for r in chosen), 16)
        self.assertEqual(chosen, select(data)['selected'])
        data['annotations'][0]['keypoints'][13*3+2] = 1
        with self.assertRaises(ValueError): select(data)

    def test_fixed_grid_and_budget(self):
        self.assertEqual(GRID, (80, 48)); self.assertEqual(SIZE, (320, 192))
        from heel_pose_refiner_v72 import SETTINGS
        self.assertEqual(SETTINGS['steps'], 240)

    def test_score_serializes_count_and_flags_separately(self):
        from heel_pose_refiner_score_v72 import record
        rgb,xy,valid=fixture(); item=example(rgb,xy,valid,1,'good')
        result=record(dict(image=dict(id=1),group='a',overlap=False),item,item['xy'].numpy(),np.ones(8),'good')
        self.assertEqual(result['baseline_available'],8)
        self.assertEqual(result['baseline_input_available'],[True]*8)

    def test_score_missing_count_and_flags(self):
        from heel_pose_refiner_score_v72 import record
        rgb,xy,valid=fixture(); item=example(rgb,xy,valid,1,'miss')
        result=record(dict(image=dict(id=1),group='a',overlap=False),item,item['xy'].numpy(),np.ones(8),'miss')
        self.assertEqual(result['baseline_available'],0); self.assertEqual(result['recovered'],8)

    def test_incomplete_scoring_refused(self):
        from unittest.mock import patch
        from pathlib import Path
        from heel_pose_refiner_score_v72 import score
        with patch('heel_pose_refiner_score_v72.plan',return_value=({},{})), patch(
                'heel_pose_refiner_score_v72.read',return_value=dict(status='in_progress',step=60)):
            with self.assertRaises(ValueError): score(Path('nonexistent-smoke-output'))

    def test_resume_weights_and_optimizer_exact(self):
        from heel_pose_refiner_probe_v72 import step
        from heel_pose_refiner_v72 import SETTINGS
        rgb, xy, valid = fixture(); loaded = {i:(rgb, xy, valid, np.ones(8)) for i in range(4)}
        rows = [dict(image=dict(id=i)) for i in range(4)]
        torch.manual_seed(10); full = PoseRefiner(); opt = torch.optim.AdamW(full.parameters(), lr=SETTINGS['lr'])
        for index in range(2): step(full, opt, rows, loaded, index)
        checkpoint = copy.deepcopy((full.state_dict(), opt.state_dict()))
        for index in range(2, 4): step(full, opt, rows, loaded, index)
        resumed = PoseRefiner(); resumed.load_state_dict(checkpoint[0])
        opt2 = torch.optim.AdamW(resumed.parameters(), lr=SETTINGS['lr']); opt2.load_state_dict(checkpoint[1])
        for index in range(2, 4): step(resumed, opt2, rows, loaded, index)
        for name, expected in full.state_dict().items():
            self.assertTrue(torch.equal(expected, resumed.state_dict()[name]), name)


if __name__ == '__main__': unittest.main()
