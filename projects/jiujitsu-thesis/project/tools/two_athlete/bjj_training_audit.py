"""Check completed synthetic optimizer runs, exact resume equality, and public-data gates."""
import argparse
from pathlib import Path

from bjj_head_train import fingerprint, verify_progress
from bjj_training_data import candidate_audit
from recovery_probe import atomic_json, digest, read


def same_tree(a, b):
    import torch
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a,b)
    if type(a) != type(b):
        return False
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(same_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a) == len(b) and all(same_tree(x,y) for x,y in zip(a,b))
    return a == b


def run(args):
    import torch
    states, progress = [], []
    for root in (args.resumed,args.direct):
        cp = read(root/'progress.json')
        verify_progress(root,cp['provenance'])
        if cp['status'] != 'complete' or cp['provenance']['mode'] != 'smoke':
            raise ValueError('This audit requires complete synthetic runs')
        for name, value in cp['provenance']['code_hashes'].items():
            if digest(root/name) != value:
                raise ValueError('Run snapshot changed')
        states.append(torch.load(root/cp['state_file'],map_location='cpu',weights_only=True))
        progress.append(cp)
    if progress[0]['provenance'] != progress[1]['provenance']:
        raise ValueError('Control settings differ')
    checks = {key:same_tree(states[0][key],states[1][key]) for key in ('head','optimizer','rng','history','step','provenance')}
    if not all(checks.values()):
        raise ValueError('Interrupted and uninterrupted runs differ: '+str(checks))
    receipt = {'status':'verified','comparison':'2+2 resumed versus 4 uninterrupted synthetic steps',
               'checks':checks,'head_fingerprint':fingerprint(states[0]['head']),
               'bjj_optimizer_steps':0,'accuracy':None,
               'inputs':{'resumed_progress_sha256':digest(args.resumed/'progress.json'),
                         'direct_progress_sha256':digest(args.direct/'progress.json'),
                         'candidates_sha256':digest(args.candidates)},
               'candidate_readiness':candidate_audit(read(args.candidates))}
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/'audit.json'
    if path.exists():
        if read(path) != receipt:
            raise ValueError('Audit differs; use a new output')
        print('Existing training audit verified without optimization.')
    else:
        atomic_json(path,receipt)
        print('Exact resume audit saved; no BJJ training performed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resumed',type=Path,default=Path('data/derived/two_athlete/training_smoke_v1'))
    parser.add_argument('--direct',type=Path,default=Path('data/derived/two_athlete/training_smoke_direct_v1'))
    parser.add_argument('--candidates',type=Path,default=Path('data/external/vicos_bjj_v1/subset_v1/candidates.json'))
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/training_infra_audit_v1'))
    run(parser.parse_args())
