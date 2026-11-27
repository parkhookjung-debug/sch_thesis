import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import zipfile

from PIL import Image
from harmony_screen import prepare, select, verify
from recovery_probe import read


class ScreenTests(unittest.TestCase):
    def selection_index(self):
        rows = []
        for seq in ('001', '003', '004', '005'):
            prefix = f'03_grappling2/{seq}_grappling2'
            for frame in range(1, 12):
                for name in (f'{prefix}/exo/cam01/images/{frame:05d}.jpg',
                             f'{prefix}/processed_data/poses2d/cam01/{frame:05d}.npy',
                             f'{prefix}/processed_data/bbox/cam01/{frame:05d}.npy'):
                    rows.append({'name': name})
        return rows

    def fixture(self):
        image = io.BytesIO()
        Image.new('RGB', (32, 18), 'green').save(image, format='JPEG')
        content = io.BytesIO()
        with zipfile.ZipFile(content, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for i in range(3):
                archive.writestr(f'{i}.jpg', image.getvalue())
        blob = content.getvalue()
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            index = [dict(name=r.filename, size=r.file_size, compressed_size=r.compress_size,
                          crc32=r.CRC, method=r.compress_type, header_offset=r.header_offset)
                     for r in archive.infolist()]
        plan = [dict(image=r['name'], sequence='synthetic', frame=i, camera='cam01')
                for i, r in enumerate(index)]
        receipt = dict(url='synthetic', archive_bytes=len(blob), archive_etag='synthetic')
        class Remote(io.BytesIO):
            def __init__(self, url, budget):
                super().__init__(blob)
                self.size, self.etag, self.transferred = len(blob), 'synthetic', 0
            def read(self, n=-1):
                data = super().read(n)
                self.transferred += len(data)
                return data
        return index, receipt, dict(plan=plan, code_hashes={}), Remote

    def test_selection_excludes_previous(self):
        plan = select(self.selection_index())
        self.assertEqual(len(plan), 6)
        self.assertEqual([r['frame'] for r in plan], [2, 6, 10]*2)
        self.assertEqual({r['sequence'] for r in plan}, {'004_grappling2', '005_grappling2'})

    def test_selection_order_independent(self):
        rows = self.selection_index()
        self.assertEqual(select(rows), select(list(reversed(rows))))

    def test_empty_selection_rejected(self):
        with self.assertRaises(ValueError):
            select([])

    def test_too_few_matched_rejected(self):
        rows = [r for r in self.selection_index() if not r['name'].endswith('00011.npy') and not r['name'].endswith('00010.npy')]
        with self.assertRaises(ValueError):
            select(rows)

    def test_partial_resume_matches_uninterrupted_samples(self):
        index, receipt, provenance, factory = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/'a', Path(temp)/'b'
            partial = prepare(a, index, receipt, provenance, 1, factory)
            self.assertEqual(len(partial['completed']), 1)
            done = prepare(a, index, receipt, provenance, 3, factory)
            whole = prepare(b, index, receipt, provenance, 3, factory)
            self.assertEqual(done['completed'], whole['completed'])
            self.assertEqual(done['artifacts']['sheet_00.jpg'], whole['artifacts']['sheet_00.jpg'])
            verify(a, done)
            self.assertEqual(read(a/'summary.json')['training_eligible'], 0)
            self.assertIsNone(read(a/'summary.json')['accuracy'])

    def test_complete_rerun_offline(self):
        index, receipt, provenance, factory = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            prepare(output, index, receipt, provenance, 3, factory)
            network = Mock(side_effect=AssertionError('Network called'))
            prepare(output, index, receipt, provenance, 3, network)
            network.assert_not_called()

    def test_tamper_rejected_before_network(self):
        index, receipt, provenance, factory = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            prepare(output, index, receipt, provenance, 1, factory)
            (output/'image_00.jpg').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'image changed'):
                prepare(output, index, receipt, provenance, 3, Mock())

    def test_index_crc_mismatch_rejected(self):
        index, receipt, provenance, factory = self.fixture()
        index[0]['crc32'] += 1
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'pinned index'):
                prepare(Path(temp), index, receipt, provenance, 3, factory)

    def test_changed_provenance_rejected(self):
        index, receipt, provenance, factory = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            prepare(Path(temp), index, receipt, provenance, 1, factory)
            with self.assertRaisesRegex(ValueError, 'Inputs/code changed'):
                prepare(Path(temp), index, receipt, dict(provenance, change=True), 3, factory)


if __name__ == '__main__':
    unittest.main()
