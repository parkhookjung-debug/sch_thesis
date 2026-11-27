import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from heel_setup_interval_launch_v1 import recover_stale_lock,process_alive


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.out=Path(self.tmp.name);self.lock=self.out/'.server.lock'
        self.lock.write_text('123');(self.out/'access.json').write_text(json.dumps(dict(store_id='same')))
        self.state=dict(pid=123,store_id='same')
        (self.out/'head.json').write_bytes(b'protected answer')
    def tearDown(self):self.tmp.cleanup()
    def test_dead_process_recovery(self):
        with patch('heel_setup_interval_launch_v1.process_alive',return_value=False):recover_stale_lock(self.out,self.state)
        self.assertFalse(self.lock.exists());self.assertEqual((self.out/'head.json').read_bytes(),b'protected answer')
    def test_live_refused(self):
        with patch('heel_setup_interval_launch_v1.process_alive',return_value=True),self.assertRaises(RuntimeError):recover_stale_lock(self.out,self.state)
        self.assertTrue(self.lock.exists())
    def test_unknown_refused(self):
        with patch('heel_setup_interval_launch_v1.process_alive',return_value=None),self.assertRaises(RuntimeError):recover_stale_lock(self.out,self.state)
        self.assertTrue(self.lock.exists())
    def test_pid_mismatch(self):
        self.state['pid']=456
        with self.assertRaises(RuntimeError):recover_stale_lock(self.out,self.state)
        self.assertTrue(self.lock.exists())
    def test_store_mismatch(self):
        self.state['store_id']='different'
        with patch('heel_setup_interval_launch_v1.process_alive',return_value=False),self.assertRaises(RuntimeError):recover_stale_lock(self.out,self.state)
        self.assertTrue(self.lock.exists())
    def test_invalid_pid(self):
        for pid in (True,0,-1,'123'):
            with self.assertRaises(ValueError):process_alive(pid)


if __name__=='__main__':unittest.main()
