from pathlib import Path
import tempfile
import unittest
from expanded_weak_train import select_rows, reference_entries, MODEL_HASH
from recovery_probe import atomic_json, digest


class ExpandedTrainingTests(unittest.TestCase):
    def cache_fixture(self, root):
        rows=[dict(sample_id='a'),dict(sample_id='b')]
        atomic_json(root/'rows_snapshot.json',rows)
        files={'rows_snapshot.json':digest(root/'rows_snapshot.json')}
        for i in range(4):
            name=f'entry_{i:03d}.pt'
            (root/name).write_bytes(b'not loaded by mapping test')
            files[name]=digest(root/name)
        state=dict(provenance=dict(total_steps=0,code_hashes={},model_sha256=MODEL_HASH),
            files=files,step=0,status='complete',state_file=None)
        atomic_json(root/'progress.json',state)
        return rows,state

    def test_cache_subset_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows,_=self.cache_fixture(root)
            result=reference_entries(root,rows[1:])
            self.assertEqual(result[('b','original')].name,'entry_002.pt')

    def test_cache_rejects_changed_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows,_=self.cache_fixture(root)
            rows[0]['new_field']='changed'
            with self.assertRaises(ValueError):
                reference_entries(root,rows)

    def test_cache_rejects_masked_teacher(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows,state=self.cache_fixture(root)
            state['provenance']['mask_packet_sha256']='not_unmasked'
            atomic_json(root/'progress.json',state)
            with self.assertRaises(ValueError):
                reference_entries(root,rows)

    def test_cache_rejects_untracked_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows,state=self.cache_fixture(root)
            del state['files']['entry_000.pt']
            atomic_json(root/'progress.json',state)
            with self.assertRaises(ValueError):
                reference_entries(root,rows)

    def fixture(self, root):
        row=dict(sample_id='0001234:pose1',automatic_weak_eligible=True,
                 identity_verified=False,training_eligible=False,
                 group_ids=['ViCoS_BJJ:unresolved_subject_pool'])
        atomic_json(root/'0001234.json',dict(rows=[row]))
        state=dict(status='complete',selected=1,completed=['0001234'],
                   files={'0001234.json':digest(root/'0001234.json')})
        atomic_json(root/'progress.json',state)
        return dict(schema_version=1,source_progress_sha256=digest(root/'progress.json'),
            reviewer_kind='AI_developer_nonblind_exclusion_only_not_expert_GT',
            all_24_previews_inspected=True,independent_ground_truth=False,
            coordinates_edited=False,excluded_images={})

    def test_weak_route_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=select_rows(root,self.fixture(root))
            self.assertEqual(len(rows),1)
            self.assertFalse(rows[0]['identity_verified'])

    def test_false_gt_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            review=self.fixture(root)
            review['independent_ground_truth']=True
            with self.assertRaises(ValueError):
                select_rows(root,review)

    def test_unknown_exclusion_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            review=self.fixture(root)
            review['excluded_images']={'elsewhere':'uncertain'}
            with self.assertRaises(ValueError):
                select_rows(root,review)

    def test_empty_selection_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            review=self.fixture(root)
            review['excluded_images']={'0001234':'uncertain'}
            with self.assertRaises(ValueError):
                select_rows(root,review)

    def test_modified_source_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            review=self.fixture(root)
            atomic_json(root/'0001234.json',dict(rows=[]))
            with self.assertRaises(ValueError):
                select_rows(root,review)


if __name__=='__main__':
    unittest.main()
