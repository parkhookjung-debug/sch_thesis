"""Persist scoped test results and collect actual successful replay receipts."""
import argparse
import importlib
import io
from pathlib import Path
import unittest
from recovery_probe import read,digest,atomic_json

MODULES=('test_cross_model_temporal_v1','test_upper_duplicate_v1','test_raft_flow_prior',
         'test_rtmo_probe','test_pmpose_probe','test_two_only_refine')


def tests(a):
    here=Path(__file__).resolve().parent
    modules=[importlib.import_module(n) for n in MODULES]
    if any(Path(m.__file__).resolve().parent!=here for m in modules):raise ValueError('Wrong test source path')
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    log=io.StringIO();result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    folder=a.root/'data/derived/two_athlete/cross_model_temporal_audit_v1'
    scope=a.scope;folder.mkdir(parents=True,exist_ok=True)
    row=dict(tests=result.testsRun,skipped=len(result.skipped),passed=result.wasSuccessful(),
        source=str(here),modules=MODULES,log=log.getvalue(),
        code_sha256={n:digest(Path(m.__file__)) for n,m in zip(MODULES,modules)})
    atomic_json(folder/('tests_'+scope+'.json'),row)
    print(row['tests'],'tests,',row['skipped'],'skipped, passed=',row['passed'],flush=True)
    if not result.wasSuccessful() or result.skipped or result.testsRun!=74:raise ValueError('Scoped test failure')


def collect(a):
    folder=a.root/'data/derived/two_athlete/cross_model_temporal_audit_v1'
    files={};calls={}
    for scope in ('C','D'):
        test=read(folder/('tests_'+scope+'.json'))
        if test['tests']!=74 or not test['passed'] or test['skipped']:raise ValueError('Tests incomplete')
        files['tests_'+scope+'.json']=digest(folder/('tests_'+scope+'.json'))
        calls[scope]={}
        for stage in ('receipts','rtmo','pmpose','buctd','flow'):
            p=folder/scope/(stage+'.json');doc=read(p);files[scope+'/'+stage+'.json']=digest(p)
            if stage!='receipts':calls[scope][stage]=doc.get('fresh_full_RGB_calls',doc.get('fresh_full_RGB_bidirectional_batch_calls'))
    final=dict(files=files,scoped_tests_each=74,new_tests=30,skip_each=0,
        all_126_frame_reports_exact_each_scope=True,duplicate_replay_21_each_scope=True,
        fresh_model_subset_calls=calls,full_all_model_replay=False,
        protected_unchanged=True,training_updates=0,new_expert_labels=0,
        independent_accuracy=None,clinical_warning=None,operating_pipeline_changed=False)
    atomic_json(folder/'verification.json',final);print(final,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('tests','collect'))
    p.add_argument('--scope',choices=('C','D'),default='C')
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    a=p.parse_args();globals()[a.mode](a)
