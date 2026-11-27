import copy
from pathlib import Path
import tempfile
import unittest
from lower_owner_reference_v15 import canonical,packet_id
from lower_owner_review_app_v15.server import Store,Conflict,make_server,sha


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.packet=self.root/'packet'
        (self.packet/'frames').mkdir(parents=True);(self.packet/'media').mkdir()
        image=self.packet/'frames/f1.png';image.write_bytes(b'qa_image_not_ground_truth')
        video=self.packet/'media/c1.mp4';video.write_bytes(b'qa_video')
        p=dict(frames=[dict(key='f1',case='c1',width=640,height=360,image_sha256=sha(image))],
               media={'c1':dict(video='media/c1.mp4',sha256=sha(video))})
        p['packet_id']=packet_id(p);(self.packet/'packet.json').write_bytes(canonical(p))
        self.store=Store(self.packet,self.root/'store',True)
    def tearDown(self):self.temp.cleanup()
    def test_blank(self):self.assertEqual(self.store.load('1')['validation']['reviewed'],0)
    def test_separate_tokens(self):self.assertNotEqual(self.store.access['tokens']['1'],self.store.access['tokens']['2'])
    def test_qa_provenance(self):self.assertEqual(self.store.load('1')['review']['annotation_source'],'qa')
    def test_mix_rejected(self):
        with self.assertRaises(ValueError):Store(self.packet,self.root/'store',False)
    def test_noop(self):
        old=self.store.load('1');self.assertEqual(self.store.save('1',old['review'],old['revision'])['revision'],old['revision'])
    def test_append_and_other_unchanged(self):
        first=self.store.load('1');second=self.store.load('2');r=copy.deepcopy(first['review']);r['reviewer_name']='QA'
        result=self.store.save('1',r,first['revision']);self.assertNotEqual(result['revision'],first['revision'])
        self.assertTrue((self.root/'store/reviewer_1/revisions'/(first['revision']+'.json')).exists())
        self.assertEqual(self.store.load('2')['revision'],second['revision'])
    def test_stale(self):
        with self.assertRaises(Conflict):self.store.save('1',self.store.load('1')['review'],'bad')
    def test_packet_hash(self):
        p=self.packet/'packet.json';data=__import__('json').loads(p.read_text());data['extra']='bad';p.write_bytes(canonical(data))
        with self.assertRaises(ValueError):Store(self.packet,self.root/'new',True)
    def test_image_hash(self):
        (self.packet/'frames/f1.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):Store(self.packet,self.root/'new',True)
    def test_exclusive_port(self):
        server=make_server(self.store,0)
        try:
            with self.assertRaises(OSError):make_server(self.store,server.server_port)
        finally:server.server_close()


if __name__=='__main__':unittest.main()
