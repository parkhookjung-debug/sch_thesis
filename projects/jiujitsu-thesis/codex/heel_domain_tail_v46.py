"""Matched minibatch head-only versus actual last-video-block domain adaptation."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_video_infer_v45 import clip_tensor

MODES=('head_only','tail_finetune')
PROTOCOL=dict(schema='heel-domain-tail-v46',modes=list(MODES),seeds=[2701,2702,2703],steps=100,
    batch_size=8,head_lr=.01,tail_lr=.0001,weight_decay=.01,training_condition='v43 add_contrast_BJJ',
    stem_frozen=True,batchnorm_statistics_frozen=True,augmentation=False,
    sampling='paired train-only uniform sampling with replacement, fixed seed per source fold',
    loss='global training class weights, weighted unreduced cross entropy averaged by minibatch size',
    head_dim=512,head_parameters=1026,tail_parameters_added=True,auxiliary_training=False,
    threshold_search=False,model_selection=False,promoted_model=False,independent_test=False,
    clinical_results=None,interpretation='small-source exploratory domain adaptation, not reliable safety warning')


def configure(tail,head,mode):
    if mode not in MODES:raise ValueError('Invalid adaptation mode')
    tail.eval().requires_grad_(mode=='tail_finetune')
    head.train().requires_grad_(True)


def sample_schedule(n,seed,fold):
    if type(n) is not int or n<=0:raise ValueError('Known nonempty training rows required')
    generator=np.random.default_rng(seed+10000*fold)
    return generator.integers(0,n,size=(PROTOCOL['steps'],PROTOCOL['batch_size'])).tolist()


def device_setup():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    if not torch.cuda.is_available():raise ValueError('Use the configured GPU adaptation environment')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch


def prepare(root,out):
    previous=root/'data/derived/two_athlete/heel_video_v45';method=read(previous/'method_plan.json')
    if read(previous/'deployment_receipt.json')['encoder_updates']!=0:raise ValueError('Frozen video source required')
    out.mkdir(parents=True,exist_ok=True)
    protected=dict(method['protected'])
    for p in previous.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    write(out/'method_plan.json',dict(protocol=PROTOCOL,tasks=method['tasks'],protected=protected,
        r3d_model=method['r3d_model'],r3d_sha256=method['r3d_sha256'],encoder_training=False,
        code_sha256=sha(Path(__file__)),frame_transform_sha256=sha(Path(__file__).with_name('heel_video_infer_v45.py'))))
    print(dict(prepared=True,BJJ_centers=216,methods=list(MODES)),flush=True)


def verify(out):
    plan=read(out/'method_plan.json')
    if plan['protocol']!=PROTOCOL or plan['code_sha256']!=sha(Path(__file__)) or plan['frame_transform_sha256']!=sha(Path(__file__).with_name('heel_video_infer_v45.py')):
        raise ValueError('Sealed domain protocol/code differs')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Prior answer or model changed')
    return plan


def stem(out):
    torch=device_setup()
    from torchvision.models.video import r3d_18,R3D_18_Weights
    plan=verify(out);cache=out/'stem_cache';cache.mkdir(exist_ok=True)
    model=None;parts=[];manifest=[];new=0
    for start in range(0,len(plan['tasks']),2):
        tasks=plan['tasks'][start:start+2];path=cache/(str(start).zfill(4)+'.npy');metadata=path.with_suffix('.json')
        if not metadata.exists():
            if model is None:
                full=r3d_18(weights=None);full.load_state_dict(torch.load(plan['r3d_model'],map_location='cpu',weights_only=True),strict=True)
                model=torch.nn.Sequential(full.stem,full.layer1,full.layer2,full.layer3).eval().requires_grad_(False).cuda()
            batch=torch.stack([clip_tensor(t,'r3d_ordered',R3D_18_Weights.KINETICS400_V1,112) for t in tasks]).cuda()
            with torch.inference_mode():a=model(batch).cpu().numpy()
            if a.shape!=(len(tasks),256,4,14,14) or not np.isfinite(a).all():raise ValueError('Frozen stem shape differs')
            save_array(path,a.astype(np.float32));write(metadata,dict(plan_sha256=sha(out/'method_plan.json'),keys=[t['key'] for t in tasks],array_sha256=sha(path)))
            new+=len(tasks)
        record=read(metadata)
        if record['plan_sha256']!=sha(out/'method_plan.json') or record['keys']!=[t['key'] for t in tasks] or record['array_sha256']!=sha(path):
            raise ValueError('Stem checkpoint differs')
        parts.append(np.load(path,allow_pickle=False));manifest.append(dict(array=path.name,sha256=sha(path),metadata_sha256=sha(metadata)))
        if start%48==0 or start+len(tasks)==216:print(dict(stem_clips=start+len(tasks),new_stem_examples=new),flush=True)
    saved=np.concatenate(parts);save_array(out/'stem_features.npy',saved)
    # Reconstruct the prior ordered-video features from the split frozen encoder.
    if (out/'stem_receipt.json').exists():
        sealed=read(out/'stem_receipt.json')
        if sealed['array_sha256']!=sha(out/'stem_features.npy'):raise ValueError('Frozen stem array differs')
        error=sealed['prior_feature_max_abs_error']
    else:
        original=r3d_18(weights=None);original.load_state_dict(torch.load(plan['r3d_model'],map_location='cpu',weights_only=True),strict=True)
        tail=original.layer4.eval().requires_grad_(False).cuda();reconstructed=[]
        with torch.no_grad():
            for start in range(0,len(saved),2):
                f=tail(torch.from_numpy(saved[start:start+2]).cuda()).mean(dim=(2,3,4))
                reconstructed.append(torch.nn.functional.normalize(f,dim=1).cpu().numpy())
        old=next(Path(p) for p in plan['protected'] if Path(p).name=='r3d_ordered.npy')
        error=float(np.max(np.abs(np.concatenate(reconstructed)-np.load(old))))
    if error>1e-5:raise ValueError('Split encoder does not reconstruct previous frozen video features')
    write(out/'stem_receipt.json',dict(method_sha256=sha(out/'method_plan.json'),array_sha256=sha(out/'stem_features.npy'),
        cache=manifest,clips=216,stem_updates=0,shape=[216,256,4,14,14],prior_feature_max_abs_error=error))
    print(dict(complete=True,new_stem_examples_this_run=new),flush=True)


def prepare_fit(root,out):
    from heel_contrast_ablation_v43 import load
    from heel_balanced_repeat_v37 import class_weights
    plan=verify(out);data=load(root)
    previous=root/'data/derived/two_athlete/heel_contrast_ablation_v43'
    folds=read(previous/'data_plan.json')['folds'];receipt=read(out/'stem_receipt.json')
    if receipt['method_sha256']!=sha(out/'method_plan.json') or receipt['array_sha256']!=sha(out/'stem_features.npy'):
        raise ValueError('Stem identity differs')
    index={t['index']:i for i,t in enumerate(plan['tasks'])}
    if set(index)!={i for i,u in enumerate(data['units']) if u['domain']=='BJJ'}:raise ValueError('Complete BJJ mapping required')
    schedule=[dict(group=f['group'],held=f['held'],train=f['training']['add_contrast_BJJ'],
                   class_weights=class_weights(data['y'][f['training']['add_contrast_BJJ']]).tolist()) for f in folds]
    if any(data['units'][i]['source_group']==f['group'] for f in schedule for i in f['train']):raise ValueError('Group leakage')
    write(out/'training_plan.json',dict(protocol=PROTOCOL,folds=schedule,targets=data['y'].tolist(),
        stem_sha256=sha(out/'stem_features.npy'),stem_receipt_sha256=sha(out/'stem_receipt.json'),
        mapping={str(k):v for k,v in index.items()},jobs=18,expected_optimizer_steps=1800,
        expected_tail_updates=900,independent_test=False))
    print(dict(prepared=True,jobs=18,optimizer_steps=1800,tail_updates=900),flush=True)


def evaluate(torch,tail,head,stem,rows,batch=8):
    output=[]
    tail.eval();head.eval()
    with torch.no_grad():
        for start in range(0,len(rows),batch):
            feature=tail(stem[rows[start:start+batch]]).mean(dim=(2,3,4))
            feature=torch.nn.functional.normalize(feature,dim=1)
            output.append(head(feature).cpu().numpy())
    return np.concatenate(output)


def fit(root,out):
    torch=device_setup()
    from torchvision.models.video import r3d_18
    method=verify(out);plan=read(out/'training_plan.json');y=np.asarray(plan['targets'],dtype=np.int64)
    if plan['protocol']!=PROTOCOL or not np.isin(y,[-100,0,1]).all() or plan['stem_sha256']!=sha(out/'stem_features.npy'):
        raise ValueError('Fixed training identity differs')
    mapping={int(k):v for k,v in plan['mapping'].items()}
    activations=torch.from_numpy(np.load(out/'stem_features.npy',allow_pickle=False)).cuda()
    new=0
    for seed in PROTOCOL['seeds']:
        for mode in MODES:
            for ordinal,fold in enumerate(plan['folds']):
                train=fold['train'];held=fold['held'];tr=[mapping[i] for i in train];he=[mapping[i] for i in held]
                model=r3d_18(weights=None);model.load_state_dict(torch.load(method['r3d_model'],map_location='cpu',weights_only=True),strict=True)
                tail=model.layer4.cuda();del model
                torch.manual_seed(seed);head=torch.nn.Linear(512,2);initial=hashlib.sha256(head.weight.detach().numpy().tobytes()+head.bias.detach().numpy().tobytes()).hexdigest();head.cuda()
                configure(tail,head,mode)
                job=out/'jobs'/str(seed)/mode/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                schedule=sample_schedule(len(train),seed,ordinal)
                if (job/'receipt.json').exists():
                    r=read(job/'receipt.json')
                    if r['plan_sha256']!=sha(out/'training_plan.json') or r['sample_schedule']!=schedule:raise ValueError('Training checkpoint differs')
                    for n,h in r['files'].items():
                        if sha(job/n)!=h:raise ValueError('Checkpoint files differ')
                    checkpoint=torch.load(job/'model.pt',map_location='cpu',weights_only=True)
                    head.load_state_dict(checkpoint['head'],strict=True)
                    if mode=='tail_finetune':tail.load_state_dict(checkpoint['tail'],strict=True)
                    logits=evaluate(torch,tail,head,activations,he)
                    if not np.allclose(logits,np.load(job/'logits.npy'),atol=1e-5,rtol=1e-5):raise ValueError('Trained model forward replay differs')
                    pred=logits.argmax(1)
                    if not np.array_equal(pred,np.load(job/'predictions.npy')):raise ValueError('Trained classification replay differs')
                else:
                    unfinished=job/'started.json'
                    if unfinished.exists():raise ValueError('Incomplete job preserved; do not silently repeat unaccounted updates')
                    write(unfinished,dict(plan_sha256=sha(out/'training_plan.json'),seed=seed,mode=mode,group=fold['group'],
                        policy='final receipt required; incomplete attempts retained separately'))
                    yy=torch.tensor(y[train],dtype=torch.long,device='cuda');weights=torch.tensor(fold['class_weights'],device='cuda')
                    groups=[dict(params=head.parameters(),lr=PROTOCOL['head_lr'])]
                    if mode=='tail_finetune':groups.append(dict(params=tail.parameters(),lr=PROTOCOL['tail_lr']))
                    optimizer=torch.optim.Adam(groups,weight_decay=PROTOCOL['weight_decay']);losses=[]
                    for local in schedule:
                        head.train();tail.eval();optimizer.zero_grad()
                        rows=[tr[i] for i in local];target=yy[local]
                        if mode=='head_only':
                            with torch.no_grad():feature=tail(activations[rows]).mean(dim=(2,3,4))
                        else:feature=tail(activations[rows]).mean(dim=(2,3,4))
                        feature=torch.nn.functional.normalize(feature,dim=1)
                        loss=(torch.nn.functional.cross_entropy(head(feature),target,reduction='none')*weights[target]).mean()
                        if not torch.isfinite(loss):raise ValueError('Nonfinite domain loss')
                        loss.backward();optimizer.step();losses.append(float(loss.detach().cpu()));new+=1
                    logits=evaluate(torch,tail,head,activations,he);pred=logits.argmax(1)
                    torch.save(dict(head={k:v.detach().cpu() for k,v in head.state_dict().items()},
                        tail={k:v.detach().cpu() for k,v in tail.state_dict().items()} if mode=='tail_finetune' else {}),job/'model.pt')
                    save_array(job/'logits.npy',logits);save_array(job/'predictions.npy',pred.astype(np.int64))
                    write(job/'receipt.json',dict(plan_sha256=sha(out/'training_plan.json'),seed=seed,mode=mode,group=fold['group'],
                        train_indices=train,held_indices=held,sample_schedule=schedule,initial_head_sha256=initial,
                        losses=losses,optimizer_steps=100,head_updates=100,tail_updates=100 if mode=='tail_finetune' else 0,
                        stem_updates=0,batchnorm_statistics_frozen=True,head_parameters=1026,
                        tail_trainable_parameters=sum(p.numel() for p in tail.parameters()) if mode=='tail_finetune' else 0,
                        files={n:sha(job/n) for n in ('model.pt','logits.npy','predictions.npy')},independent_test=False))
                print(dict(seed=seed,mode=mode,group=fold['group'],held_centers=len(held),correct_centers=int((pred==y[held]).sum())),flush=True)
                del tail,head;torch.cuda.empty_cache()
    records=[read(p) for p in (out/'jobs').rglob('receipt.json')]
    if sum(r['optimizer_steps'] for r in records)!=1800 or sum(r['tail_updates'] for r in records)!=900:
        raise ValueError('Domain update accounting differs')
    verify(out)
    write(out/'fit_receipt.json',dict(plan_sha256=sha(out/'training_plan.json'),optimizer_steps_total=1800,
        tail_updates=900,stem_updates=0,jobs={str(p.relative_to(out)):sha(p) for p in (out/'jobs').rglob('receipt.json')}))
    print(dict(complete=True,optimizer_steps_this_run=new,optimizer_steps_total=1800,tail_updates_total=900),flush=True)


def report(out,root):
    from heel_contrast_ablation_v43 import load,score
    data=load(root);plan=read(out/'training_plan.json');verify(out)
    if plan['targets']!=data['y'].tolist():raise ValueError('Frozen human targets differ')
    fit_receipt=read(out/'fit_receipt.json')
    if fit_receipt['plan_sha256']!=sha(out/'training_plan.json'):raise ValueError('Training receipt differs')
    for p,h in fit_receipt['jobs'].items():
        if sha(out/p)!=h:raise ValueError('Trained job receipt differs')
    summaries=[]
    for seed in PROTOCOL['seeds']:
        for mode in MODES:
            all_rows=[];all_p=[];per_group=[]
            for ordinal,fold in enumerate(plan['folds']):
                folder=out/'jobs'/str(seed)/mode/str(ordinal);record=read(folder/'receipt.json')
                for n,h in record['files'].items():
                    if sha(folder/n)!=h:raise ValueError('Trained artifact differs')
                pred=np.load(folder/'predictions.npy',allow_pickle=False);held=fold['held']
                if mode=='tail_finetune':
                    base=read(out/'jobs'/str(seed)/'head_only'/str(ordinal)/'receipt.json')
                    if record['initial_head_sha256']!=base['initial_head_sha256'] or record['sample_schedule']!=base['sample_schedule']:
                        raise ValueError('Paired training comparison differs')
                all_rows.extend(held);all_p.extend(pred.tolist());per_group.append(dict(group=fold['group'],scores=score(data,held,pred)))
            scopes={}
            for scope,ref in [('all_BJJ',None),('old_primary','old'),('new_Strong','new'),('Cobrinha','contrast')]:
                pos=[j for j,i in enumerate(all_rows) if ref is None or data['units'][i]['reference_set']==ref]
                scopes[scope]=score(data,[all_rows[j] for j in pos],np.asarray(all_p)[pos])
            macro=[p['scores']['windows']['balanced_accuracy'] for p in per_group]
            summaries.append(dict(seed=seed,mode=mode,scopes=scopes,per_group=per_group,
                group_macro_balanced_accuracy=float(np.mean([v for v in macro if v is not None]))))
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,optimizer_steps_total=1800,
        head_updates=1800,tail_updates=900,stem_updates=0,trained_heads=18,trained_tails=9,
        independent_test=False,promoted_model=False,clinical_results=None))
    r=read(out/'comparison.json');lines=['# 영상 특징 블록 도메인 미세조정 v46','','고정 R3D18 특징의 분류기 학습과 마지막 특징 블록의 실제 미세조정을 같은 조건에서 비교했다.',
        '같은 원본 그룹 제외, 같은 초기 분류기, 같은 100개 미니배치, 같은 head 학습률이다. BatchNorm 통계와 stem~layer3는 고정했다.',
        '새 optimizer 업데이트 1,800회 중 마지막 영상 블록이 업데이트된 단계는 900회다. 단위 테스트의 합성 입력 업데이트는 이 수치와 별도다.','',
        '| 조건 | 균형 정확도 | 비파지 특이도 | 파지 재현율 | 그룹 평균 균형 정확도 | 오탐 시간(초) |',
        '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        rows=[s for s in r['summaries'] if s['mode']==mode]
        values=[np.mean([s['scopes']['all_BJJ']['windows'][k] for s in rows]) for k in ('balanced_accuracy','specificity','positive_recall')]
        macro=np.mean([s['group_macro_balanced_accuracy'] for s in rows]);fp=np.mean([s['scopes']['all_BJJ']['aggregate']['duration_counts']['fp_s'] for s in rows])
        lines.append(f'| {mode} | '+' | '.join(f'{v:.4f}' for v in values)+f' | {macro:.4f} | {fp:.3f} |')
    lines+=['','## 해석 제한','','- v45는 전체 배치 분류기였다. 이번 미니배치 기준과의 점수 차이를 미세조정 효과라고 부르지 않는다. 미세조정 효과는 위의 동일 미니배치 두 조건끼리 비교한다.',
        '- tail 조건은 영상 블록의 추가 파라미터를 학습하므로 고정 선형 분류기와 학습 용량이 다르다.',
        '- 프레임 전처리는 v45 전체 화면 letterbox를 그대로 사용했다. 공식 center-crop 레시피를 재현한 결과가 아니다.',
        '- 원본 그룹 3개와 AI 보조 단일 검토자 답지뿐이며 한 그룹의 비파지 중심은 1개다. 독립 우월성 또는 임상적 확실성을 주장하지 않는다.',
        '- 현재 작업은 파지 형태 상태 분류다. 관절 소유자, 실제 접촉, 힘·토크, 부상 발생, 실시간 경고는 미평가다.',
        '- 어떤 모델도 배포 경고로 승격하지 않았고 원래 답지·모델·실패 결과를 보존했다.','']
    p=out/'report.md';content='\n'.join(lines)
    if p.exists() and p.read_text(encoding='utf-8')!=content:raise ValueError('Frozen report differs')
    if not p.exists():p.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={p.name:sha(p) for p in (out/'comparison.json',out/'training_plan.json',p)},
        annotation_writes=0,optimizer_steps_total=1800,tail_updates=900,independent_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('prepare','stem','prepare_fit','fit','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.action=='prepare':prepare(a.root,a.output)
    elif a.action=='stem':stem(a.output)
    elif a.action=='prepare_fit':prepare_fit(a.root,a.output)
    elif a.action=='fit':fit(a.root,a.output)
    else:report(a.output,a.root)
