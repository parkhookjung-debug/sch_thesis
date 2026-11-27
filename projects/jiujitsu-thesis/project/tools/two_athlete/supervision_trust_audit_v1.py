"""Bounded fresh-evidence and model-resume audits with independent stage receipts."""
from pathlib import Path
import torch
import supervision_trust_experiment_v1 as exp
from supervision_trust_v1 import ARMS, derive
from paired_decoder_v1 import RuntimeHead, image_geometry
from rotation_occlusion_audit_v1 import exact
from buctd_domain import verify
from bjj_head_train import fingerprint
from recovery_probe import read, digest, atomic_json
from ai_owner_train import merged


def report_contract(a):
    prov,doc,packet=exp.contract(a)
    cp=verify(a.trust_output/'trust',prov)
    if cp['status']!='complete' or len(cp['completed'])!=36:
        raise ValueError('Incomplete uncertainty evidence')
    manifest=read(a.trust_output/'report_manifest.json')
    if manifest['contract']!=prov:raise ValueError('Changed report provenance')
    for name,sha in manifest['files'].items():
        if digest(a.trust_output/name)!=sha:raise ValueError('Changed result artifact')
    for name,sha in packet['protected'].items():
        if digest(a.root/name)!=sha:raise ValueError('Changed original model or annotation')
    return prov,doc,cp,manifest


def receipt(a,name,data):
    a.trust_audit.mkdir(parents=True,exist_ok=True)
    data.update(execution_source=str(Path(__file__).resolve()), experiment=str(a.trust_output.resolve()),
                summary_sha256=digest(a.trust_output/'summary.json'),
                audit_code_sha256=digest(Path(__file__)))
    atomic_json(a.trust_audit/name,data)


def evidence(a):
    prov,doc,cp,_=report_contract(a)
    model,_=exp.prior.prior.loaded(a,'fusion_robust',prov['prior']['prior'])
    model.requires_grad_(False); frozen=fingerprint(model.state_dict())
    if frozen!=cp['frozen_fingerprint']:raise ValueError('Frozen teacher changed')
    for index,job in enumerate(doc['jobs']):
        source=exp.source(a,index);views=[]
        original=torch.load(a.run/'inputs'/f'train_{index:03d}_clean.pt',weights_only=True)
        for variant in ('clean','noisy','stress'):
            row=torch.load(a.run/'inputs'/f'train_{index:03d}_{variant}.pt',weights_only=True)
            if (not torch.equal(row['tensor'][:,:3],original['tensor'][:,:3])
                    or not torch.equal(row['centers'],original['centers'])
                    or not torch.equal(row['scales'],original['scales'])
                    or row['upper_valid'][:,11:].any()):
                raise ValueError('Condition evidence changed image/geometry or leaked lower prompts')
            with torch.inference_mode():views.append(model(row['tensor'].cuda()).cpu().clone())
        views=torch.stack(views)
        saved=torch.load(a.trust_output/'trust'/f'{index:03d}.pt',weights_only=True)
        fresh=derive(views,source)
        if not torch.equal(views[0],source['previous_prediction']) or not torch.equal(views,saved['views']):
            raise ValueError('Fresh teacher views differ')
        if not all(exact(value,saved[key]) for key,value in fresh.items()):
            raise ValueError('Trust no longer reconstructs exactly')
        if saved['group']!=job['group'] or saved['image_id']!=source['image_id'] or saved['flip']!=source['flip']:
            raise ValueError('Trust association differs')
        print(f'Fresh condition evidence {index+1}/36',flush=True)
    if fingerprint(model.state_dict())!=frozen:raise ValueError('Teacher or BN changed')
    receipt(a,'evidence.json',dict(fresh_condition_RGB_forwards=108,
        trust_inputs_reconstructed_exactly=36, original_clean_maps_exact=True,
        original_supervision_preserved=True, lower_prompt_leakage=False,
        frozen_teacher_and_BN_unchanged=True, no_new_negatives=True))


def models(a):
    prov,_,_,before=report_contract(a);states=[];arms={}
    order=exp.prior.prior.focus.prior.input_order('expanded18')
    previous=torch.load(a.pair_output/'independent/state_080.pt',weights_only=True)
    for arm in ARMS:
        cp=verify(a.trust_output/arm,exp.training_contract(a,prov,arm))
        final=torch.load(a.trust_output/arm/cp['state_file'],weights_only=True)
        if cp['status']!='complete' or cp['step']!=80 or [h['input_index'] for h in final['history']]!=order:
            raise ValueError('Incomplete training or unequal order')
        if fingerprint(final['learned'])!=cp['final_fingerprint']:
            raise ValueError('Changed final state')
        if arm=='control':
            if not exact(final['learned'],previous['learned']) or not exact(final['optimizer'],previous['optimizer']):
                raise ValueError('Control weights or AdamW differ from previous independent80')
            for old,new in zip(previous['history'],final['history']):
                if old!={key:new[key] for key in old}:raise ValueError('Control legacy history differs')
        model=exp.prior.decoder(a,'independent')
        states.append(fingerprint(model.state_dict()))
        if states[-1]!=cp['initial_fingerprint'] or cp['parameters']!=28034:
            raise ValueError('Unequal initialization or budget')
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.)
        start=torch.load(a.trust_output/arm/'state_020.pt',weights_only=True)
        expected=torch.load(a.trust_output/arm/'state_040.pt',weights_only=True)
        model.load_state_dict(start['learned']);opt.load_state_dict(start['optimizer']);history=list(start['history'])
        for step in range(20,40):
            history.append(dict(step=step+1,input_index=order[step],**exp.update(model,opt,exp.row(a,order[step]),arm)))
        if not exact(model.state_dict(),expected['learned']) or not exact(opt.state_dict(),expected['optimizer']) or history!=expected['history']:
            raise ValueError('Training continuation differs')
        arms[arm]=dict(parameters=28034,main_updates=80,exact_resume_20_to_40=True)
        del model,opt,final,start,expected
        torch.cuda.empty_cache()
    if len(set(states))!=1:raise ValueError('Different starting states')
    model,api=exp.prior.prior.loaded(a,'fusion_robust',prov['prior']['prior'])
    model.requires_grad_(False);frozen=fingerprint(model.state_dict());original=model.final_layer
    maps=torch.load(a.trust_output/'report_maps.pt',weights_only=True)
    prepared=read(a.pair_output/'prepared.json')
    for arm in ('initial',*ARMS):
        decoder=exp.prior.decoder(a,'independent').eval()
        if arm!='initial':decoder.load_state_dict(torch.load(a.trust_output/arm/'state_080.pt',weights_only=True)['learned'])
        for case in prepared['cases']:
            key=case['key'];raw=[]
            for flip in (0,1):
                row=torch.load(a.run/'inputs'/f'{key}_clean_{flip}.pt',weights_only=True)
                geometry=image_geometry(row['centers'].numpy(),row['scales'].numpy(),api[2],bool(flip))
                model.final_layer=RuntimeHead(original.base,decoder,geometry).eval()
                with torch.inference_mode():raw.append(model(row['tensor'].cuda()).cpu().clone())
            if not torch.equal(merged(*raw),maps[f'{arm}/{key}']):
                raise ValueError(f'Assembled RGB output differs: {arm}/{key}')
        print(f'{arm}: assembled RGB exact on all eight cases',flush=True)
    model.final_layer=original
    if fingerprint(model.state_dict())!=frozen:raise ValueError('Runtime changed frozen network')
    del model,original,decoder,previous
    torch.cuda.empty_cache()
    exp.report(a)
    if read(a.trust_output/'report_manifest.json')!=before:raise ValueError('Report replay differs')
    receipt(a,'models.json',dict(arms=arms,equal_initialization=True,
        control_state_optimizer_legacy_history_exact_previous=True,
        disposable_resume_updates=80,assembled_full_RGB_forwards=80,
        assembled_RGB_exact=True,cached_report_decoder_calls=260,report_exact=True,
        frozen_runtime_and_BN_unchanged=True,independent_accuracy=None,
        automatic_deployment=False))


def finalize(a):
    report_contract(a)
    evidence=read(a.trust_audit/'evidence.json');models=read(a.trust_audit/'models.json')
    for data in (evidence,models):
        if (data['summary_sha256']!=digest(a.trust_output/'summary.json')
                or data['audit_code_sha256']!=digest(Path(__file__))
                or data['execution_source']!=str(Path(__file__).resolve())
                or data['experiment']!=str(a.trust_output.resolve())):
            raise ValueError('Mixed-path or stale stage receipts')
    receipt(a,'audit.json',dict(evidence=evidence,models=models,
        completed_full_RGB_forwards=188,disposable_resume_updates=80,
        main_optimizer_updates=320,new_expert_labels=0,independent_accuracy=None,
        risk_warning=None,automatic_deployment=False,protected_originals_unchanged=True))
    print('Full audit complete: 188 RGB forwards, 80 disposable resume updates',flush=True)


if __name__=='__main__':
    parser=exp.defaults()
    parser.add_argument('--trust-audit',type=Path,default=Path('output/supervision_trust_audit_v1'))
    parser.add_argument('--trust-audit-stage',choices=('evidence','models','finalize','all'),default='all')
    a=parser.parse_args();torch.set_num_threads(4)
    if a.trust_audit_stage=='all':evidence(a);models(a);finalize(a)
    else:globals()[a.trust_audit_stage](a)
