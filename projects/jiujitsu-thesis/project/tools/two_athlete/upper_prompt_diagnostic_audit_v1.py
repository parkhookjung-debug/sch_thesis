"""Fresh reconstruction audit for all upper-only core prompts, then RGB replay."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import upper_prompt_diagnostic_v1 as exp
from buctd_core import prepare_inputs
from buctd_domain import verify
from recovery_probe import digest, atomic_json


def check(a,key,rgb,boxes,xy,valid,api,flip=False):
    q,v=exp.core_prompt(xy,valid)
    inputs=prepare_inputs(rgb,boxes,q,v,api,'prenet')
    expected=torch.from_numpy(inputs[0])
    if flip:
        condition=api[2].flip_hm(expected[:,3:].clone(),api[1],
            torch.from_numpy(inputs[3]).clone(),torch.from_numpy(inputs[4]).clone())
        expected=torch.cat((expected[:,:3].flip(3),condition),1)
    row=torch.load(a.prompt_output/'inputs'/f'{key}.pt',weights_only=True)
    original=torch.load(a.run/'inputs'/f'{key}.pt',weights_only=True)
    if not torch.equal(expected,row['tensor']) or not torch.equal(torch.tensor(v),row['upper_valid']):
        raise ValueError('Fresh core condition reconstruction differs')
    if row['role']!='diagnostic_only' or row['independent_ground_truth'] is not False or row['measurement_eligible'] is not False:
        raise ValueError('Diagnostic role improperly promoted')
    if v[:,7:].any() or min(v.sum(1))<2 or not np.array_equal(q,xy):
        raise ValueError('Core coordinates changed or invalid points used')
    if not torch.equal(row['tensor'][:,:3],original['tensor'][:,:3]) or not torch.equal(torch.tensor(inputs[1]),original['centers']) or not torch.equal(torch.tensor(inputs[2]),original['scales']):
        raise ValueError('Diagnostic changed RGB/crop')


def run(a):
    prov,doc,packet=exp.contract(a);cp=verify(a.prompt_output/'inputs',prov)
    if cp['status']!='complete' or len(cp['completed'])!=52:raise ValueError('Missing core input')
    _,old_rest=exp.prior.focus.prior.base.contract(a)
    _,intake,labels,_=exp.prior.focus.prior.source_contract(a)
    api=exp.prior.focus.prior.base.prior.vendor_api(a.vendor,a.runtime,'prenet')
    checked=0
    for index,job in enumerate(doc['jobs']):
        original=exp.prior.focus.prior.row(a,job)
        rgb,boxes,xy,valid=exp.prior.pixels(a,job,original,old_rest,intake,labels)
        check(a,f'train_{index:03d}_clean',rgb,boxes,xy,valid,api);checked+=1
    for key,path,boxes,xy,valid in exp.cases(a,packet):
        rgb=np.asarray(Image.open(path).convert('RGB'))
        for flip in (0,1):check(a,f'{key}_clean_{flip}',rgb,boxes,xy,valid,api,bool(flip));checked+=1
    if not a.inputs_only:exp.audit(a)
    a.prompt_audit.mkdir(parents=True,exist_ok=True)
    atomic_json(a.prompt_audit/'inputs_audit.json',dict(core_tensors_reconstructed_exactly=checked,
        RGB_and_geometry_preserved=True,lower_prompt_leakage=False,core_points_invented=0,
        inputs_are_diagnostic_only=True,no_training_or_new_ground_truth=True,
        original_inputs_manifest_sha256=prov['input_manifest_sha256'],
        audit_code_sha256=digest(Path(__file__))))
    print('52 fresh input reconstructions exact; no lower leakage',flush=True)


if __name__=='__main__':
    p=exp.prior.defaults();p.set_defaults(run=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/upper_robust_v1'))
    p.add_argument('--prompt-output',type=Path,default=Path('output/upper_prompt_diagnostic_v1'))
    p.add_argument('--prompt-audit',type=Path,default=Path('output/upper_prompt_diagnostic_audit_v1'))
    p.add_argument('--inputs-only',action='store_true')
    run(p.parse_args())
