"""Native mapping, padding exclusion, strict key conversion, and paired training."""
import copy
import unittest
import numpy as np
from heel_dino_features_v60 import METHOD, frame_tasks, normalize, pool_tokens, rename_weights, window_features
from heel_dino_compare_v60 import CONDITIONS, PROTOCOL, fit_spatial, replay_spatial
from heel_source_ablation_v52 import forward
from heel_videomae_compare_v54 import fit


def checkpoint():
    return {f'encoder.layer.{i}.{p}.{s}': object() for i in range(12)
        for p in ('attention.attention.query', 'attention.attention.key', 'attention.attention.value', 'attention.output.dense')
        for s in ('weight', 'bias')}


def task(index=0, key='a', image='fake.png'):
    return dict(index=index, key=key, source_group='source', frames=[dict(image=image, image_sha256='a'*64) for _ in range(16)])


def synthetic():
    rng = np.random.default_rng(3)
    x = normalize(rng.normal(size=(4, 768)))
    tiles = normalize(rng.normal(size=(4, 12, 768)))
    return x, tiles, np.array([0, 1, 0, 1], np.int64)


class DinoTest(unittest.TestCase):
    def test_rename_count(self):
        _, mapping = rename_weights(checkpoint()); self.assertEqual(len(mapping), 96)

    def test_rename_value_identity(self):
        state = checkpoint(); result, mapping = rename_weights(state)
        self.assertTrue(all(result[new] is state[old] for old, new in mapping.items()))

    def test_missing_projection_rejected(self):
        state = checkpoint(); state.pop(next(iter(state)))
        with self.assertRaises(ValueError): rename_weights(state)

    def test_collision_rejected(self):
        state = checkpoint(); state['encoder.layer.0.attention.q_proj.weight'] = object()
        with self.assertRaises(ValueError): rename_weights(state)

    def test_nonprojection_unchanged(self):
        state = checkpoint(); marker = object(); state['layernorm.weight'] = marker
        result, _ = rename_weights(state); self.assertIs(result['layernorm.weight'], marker)

    def test_pool_shape(self):
        import torch
        a, b = pool_tokens(torch.ones((2, 1025, 768)))
        self.assertEqual(tuple(a.shape), (2, 768)); self.assertEqual(tuple(b.shape), (2, 12, 768))

    def test_padding_excluded(self):
        import torch
        hidden = torch.ones((1, 1025, 768)); patches = hidden[:, 1:].reshape(1, 32, 32, 768)
        patches[:, :7] = 1000.; patches[:, 25:] = 1000.
        _, tiles = pool_tokens(hidden); self.assertTrue(torch.equal(tiles, torch.ones_like(tiles)))

    def test_pool_row_means(self):
        import torch
        hidden = torch.zeros((1, 1025, 768)); patches = hidden[:, 1:].reshape(1, 32, 32, 768)
        patches[:, :, :, 0] = torch.arange(32).view(1, 32, 1)
        _, tiles = pool_tokens(hidden)
        np.testing.assert_allclose(tiles[0, :, 0].numpy(), [9.5]*4+[15.5]*4+[21.5]*4)

    def test_pool_column_order(self):
        import torch
        hidden = torch.zeros((1, 1025, 768)); patches = hidden[:, 1:].reshape(1, 32, 32, 768)
        patches[:, :, :, 0] = torch.arange(32).view(1, 1, 32)
        _, tiles = pool_tokens(hidden)
        np.testing.assert_allclose(tiles[0, :, 0].numpy(), [3.5, 11.5, 19.5, 27.5]*3)

    def test_normalization_unit(self):
        a = normalize(np.ones((3, 12, 768)))
        np.testing.assert_allclose(np.linalg.norm(a, axis=-1), 1., atol=1e-5)

    def test_normalization_dtype(self):
        self.assertEqual(normalize(np.ones((3, 768), np.float64)).dtype, np.float32)

    def test_bad_norm_or_shape(self):
        with self.assertRaises(ValueError): normalize(np.zeros((3, 768)))
        with self.assertRaises(ValueError): normalize(np.full((3, 768), np.nan))
        import torch
        with self.assertRaises(ValueError): pool_tokens(torch.ones((1, 257, 768)))

    def test_native_frame_reuse(self):
        frames, windows = frame_tasks([task(), task(1, 'b')])
        self.assertEqual(len(frames), 1); self.assertEqual(windows[0]['frames'], [0]*16)
        self.assertEqual(windows[1]['frames'], [0]*16)

    def test_conflicting_hash_rejected(self):
        a = task(); b = task(1, 'b'); b['frames'][0]['image_sha256'] = 'f'*64
        with self.assertRaises(ValueError): frame_tasks([a, b])

    def test_temporal_count_and_unique_keys(self):
        a = task(); a['frames'].pop()
        with self.assertRaises(ValueError): frame_tasks([a])
        with self.assertRaises(ValueError): frame_tasks([task(), task(1)])

    def test_ordered_index_contract(self):
        with self.assertRaises(ValueError): frame_tasks([task(1)])

    def test_center_is_eighth_index(self):
        rng = np.random.default_rng(5); cls = normalize(rng.normal(size=(16, 768))); tiles = normalize(rng.normal(size=(16, 12, 768)))
        r = window_features(cls, tiles, [dict(frames=list(range(16)))])
        np.testing.assert_array_equal(r['dino_center'][0], cls[8])

    def test_window_mean_order_invariant(self):
        rng = np.random.default_rng(5); cls = normalize(rng.normal(size=(16, 768))); tiles = normalize(rng.normal(size=(16, 12, 768)))
        a = window_features(cls, tiles, [dict(frames=list(range(16)))])
        b = window_features(cls, tiles, [dict(frames=list(reversed(range(16))))])
        np.testing.assert_allclose(a['dino_window'], b['dino_window'], atol=1e-7)

    def test_window_tile_normalization(self):
        cls = normalize(np.ones((16, 768))); tiles = normalize(np.ones((16, 12, 768)))
        a = window_features(cls, tiles, [dict(frames=list(range(16)))])
        for n, value in a.items(): np.testing.assert_allclose(np.linalg.norm(value, axis=-1), 1., atol=1e-5)

    def test_window_bad_indices(self):
        cls = normalize(np.ones((16, 768))); tiles = normalize(np.ones((16, 12, 768)))
        with self.assertRaises(ValueError): window_features(cls, tiles, [dict(frames=list(range(1, 17)))])
        with self.assertRaises(ValueError): window_features(cls, tiles, [dict(frames=[0]*15)])

    def test_zero_query_exact_baseline(self):
        x, tiles, _ = synthetic(); w = np.ones((2, 768), np.float32); b = np.zeros(2, np.float32)
        logits, _ = replay_spatial(x, tiles, w, b, np.zeros(768, np.float32))
        np.testing.assert_array_equal(logits, forward(x, w, b))

    def test_attention_weights_sum_one(self):
        x, tiles, _ = synthetic()
        _, a = replay_spatial(x, tiles, np.ones((2, 768), np.float32), np.zeros(2, np.float32), np.ones(768, np.float32))
        np.testing.assert_allclose(a.sum(1), 1., atol=1e-6); self.assertTrue((a >= 0).all())

    def test_repeat_replay(self):
        x, tiles, _ = synthetic(); args = (x, tiles, np.ones((2, 768), np.float32), np.zeros(2, np.float32), np.zeros(768, np.float32))
        a = replay_spatial(*args); b = replay_spatial(*args)
        for i, j in zip(a, b): np.testing.assert_array_equal(i, j)

    def test_invalid_spatial_shape(self):
        x, tiles, y = synthetic()
        with self.assertRaises(ValueError): fit_spatial(x, tiles[:, :11], y, x, tiles, 2701)

    def test_paired_initial_linear_head(self):
        x, tiles, y = synthetic(); a = fit(x, y, x, 2701); b = fit_spatial(x, tiles, y, x, tiles, 2701)
        self.assertEqual(a['initial_sha256'], b['initial_sha256']); self.assertEqual(a['train_class_weights'], b['train_class_weights'])

    def test_spatial_training_deterministic(self):
        x, tiles, y = synthetic(); a = fit_spatial(x, tiles, y, x, tiles, 2701); b = fit_spatial(x, tiles, y, x, tiles, 2701)
        for n in ('weight', 'bias', 'query', 'logits', 'attention'): np.testing.assert_array_equal(a[n], b[n])

    def test_unknown_training_label_rejected(self):
        x, tiles, y = synthetic(); y[0] = -100
        with self.assertRaises(ValueError): fit_spatial(x, tiles, y, x, tiles, 2701)

    def test_scoring_dependencies_present(self):
        from heel_dino_compare_v60 import score, diagnostics
        self.assertTrue(callable(score)); self.assertTrue(callable(diagnostics))

    def test_budget_and_resolution_controls(self):
        self.assertEqual(PROTOCOL['expected_new_heads'], 5*3*8); self.assertEqual(PROTOCOL['expected_scored_jobs'], len(CONDITIONS)*3*8)
        self.assertEqual(METHOD['inputs'], [224, 448]); self.assertEqual(PROTOCOL['expected_optimizer_steps'], 12000)

    def test_no_owner_or_clinical_claim(self):
        self.assertFalse(PROTOCOL['joint_owner_validated']); self.assertIsNone(PROTOCOL['clinical_results'])
        self.assertFalse(PROTOCOL['independent_test']); self.assertFalse(PROTOCOL['production_model_modified'])


if __name__ == '__main__': unittest.main()
