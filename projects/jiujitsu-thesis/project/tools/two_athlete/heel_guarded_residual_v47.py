"""Frozen champion plus zero-start bounded logit correction, source-held diagnosis."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import class_weights
from heel_contrast_ablation_v43 import load,score
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write

VARIANTS=('frozen_teacher','free_motion_residual','bounded_mean_residual','bounded_motion_residual')
PROTOCOL=dict(schema='heel-guarded-residual-v47',variants=list(VARIANTS),seeds=[2701,2702,2703],
    steps=100,lr=.001,weight_decay=.01,hidden_dim=32,input_dim=1024,trainable_parameters=32833,
    teacher='frozen v43 temporal_mean/add_contrast_BJJ source-held head',
    temporal_feature='mean(last 8 native frame embeddings) - mean(first 8)',
    same_training_rows='v43 add_contrast_BJJ; complete original group excluded',
    bound=.5,correction='add [-delta/2,+delta/2] to frozen binary logits',
    initial_output='exact zero delta; identical teacher logits',
    preservation='T=2 KL on old training centers where teacher matches human target',
    preservation_lambda=1.,preservation_temperature=2.,
    all_human_training_labels_used=True,teacher_soft_targets_are_not_human_truth=True,
    teacher_weights_frozen=True,encoder_updates=0,threshold_search=False,model_selection=False,
    guarantee='teacher decision preserved when absolute teacher logit margin exceeds bound',
    guarantee_is_not_accuracy=True,promoted_model=False,independent_test=False,clinical_results=None,
    paper_relationship='inspired by distillation and zero-start residual ideas; NOT LwF/ReZero reproduction')


def adapter(seed):
    import torch
    torch.manual_seed(seed)
    model=torch.nn.Sequential(torch.nn.Linear(1024,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
    torch.nn.init.zeros_(model[2].weight);torch.nn.init.zeros_(model[2].bias)
    return model


def corrected_logits(base,raw,bounded):
    import torch
    if base.ndim!=2 or base.shape[1]!=2 or raw.shape not in ((len(base),),(len(base),1)):
        raise ValueError('Paired binary logits and scalar residual required')
    if not torch.isfinite(base).all() or not torch.isfinite(raw).all():raise ValueError('Nonfinite logits')
    delta=raw.reshape(-1)
    if bounded:delta=PROTOCOL['bound']*torch.tanh(delta)
    return base+torch.stack([-delta*.5,delta*.5],dim=1),delta


def transitions(y,before,after):
    y=np.asarray(y);before=np.asarray(before);after=np.asarray(after)
    if y.ndim!=1 or y.shape!=before.shape or y.shape!=after.shape or not np.isin(y,[-100,0,1]).all() or not np.isin(before,[0,1]).all() or not np.isin(after,[0,1]).all():
        raise ValueError('Known/unknown binary transition mapping required')
    known=y>=0;old=before==y;new=after==y
    return dict(known_centers=int(known.sum()),unchanged=int((known&(before==after)).sum()),
        changed=int((known&(before!=after)).sum()),fixed_errors=int((known&~old&new).sum()),
        introduced_errors=int((known&old&~new).sum()),
        remaining_errors=int((known&~new).sum()))


def inputs(root):
    data=load(root);base=root/'data/derived/two_athlete'
    folders=dict(old=base/'heel_binary_comparison_v36',new=base/'heel_new_review_v38',
                 contrast=base/'heel_hard_negative_v41/review')
    frame={k:np.load(p/'frame_features.npy',allow_pickle=False) for k,p in folders.items()}
    motion=[]
    for u in data['units']:
        rows=frame[u['reference_set']][u['frame_rows']]
        if rows.shape!=(16,512) or u['center_frame_row']!=u['frame_rows'][8]:raise ValueError('Native 16-frame mapping differs')
        motion.append(rows[8:].mean(axis=0)-rows[:8].mean(axis=0))
    z=np.concatenate([data['x']['temporal_mean'],np.asarray(motion,np.float32)],axis=1).astype(np.float32)
    if not np.isfinite(z).all():raise ValueError('Finite motion features required')
    teacher=base/'heel_contrast_ablation_v43';old=read(teacher/'data_plan.json')
    if old['units']!=data['units'] or old['targets']!=data['y'].tolist():raise ValueError('Exact teacher data rows required')
    protected=dict(data['protected'])
    for p in teacher.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    for version in ('heel_context_v44','heel_video_v45','heel_domain_tail_v46'):
        for name in ('comparison.json','deployment_receipt.json'):
            p=base/version/name;protected[str(p)]=sha(p)
    for p in folders.values():protected[str(p/'frame_features.npy')]=sha(p/'frame_features.npy')
    return data,z,old['folds'],teacher,protected


def prepare(root,out):
    data,z,folds,teacher,protected=inputs(root)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'protocol.json',PROTOCOL)
    write(out/'data_plan.json',dict(protocol=PROTOCOL,folds=folds,targets=data['y'].tolist(),protected=protected,
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_guarded_residual_v47.py','heel_contrast_ablation_v43.py','heel_balanced_repeat_v37.py')},
        jobs=36,new_adapters=27,reused_teachers=9,expected_optimizer_steps=2700,BJJ_centers=216,
        independent_test=False,thresholds_fixed_before_results=True))
    print(dict(prepared=True,jobs=36,adapters=27,expected_optimizer_steps=2700),flush=True)


def fit_adapter(z,base,y,anchor,seed,bounded,mean_only):
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    zz=np.asarray(z,np.float32).copy()
    if mean_only:zz[:,512:]=0
    x=torch.from_numpy(zz);teacher=torch.tensor(np.asarray(base,np.float32));yy=torch.tensor(np.asarray(y,np.int64))
    if x.ndim!=2 or x.shape[1]!=1024 or len(x)!=len(yy):raise ValueError('Matched residual rows required')
    weights=torch.tensor(class_weights(np.asarray(y,np.int64)));keep=torch.tensor(np.asarray(anchor,bool))
    if keep.shape!=(len(y),):raise ValueError('Training-only preservation mask required')
    model=adapter(seed);initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    with torch.no_grad():first,_=corrected_logits(teacher,model(x),bounded)
    if not torch.equal(first,teacher):raise ValueError('Zero-start adapter does not preserve teacher')
    optimizer=torch.optim.Adam(model.parameters(),lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    losses=[]
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad();logits,delta=corrected_logits(teacher,model(x),bounded)
        ce=torch.nn.functional.cross_entropy(logits,yy,weight=weights);preservation=ce*0
        if bounded and keep.any():
            t=PROTOCOL['preservation_temperature']
            preservation=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits[keep]/t,dim=1),
                torch.nn.functional.softmax(teacher[keep]/t,dim=1),reduction='batchmean')*t*t
        loss=ce+PROTOCOL['preservation_lambda']*preservation
        if not torch.isfinite(loss):raise ValueError('Nonfinite residual loss')
        loss.backward();optimizer.step();losses.append(dict(ce=float(ce.detach()),preservation=float(preservation.detach())))
    return model,dict(initial_sha256=initial,losses=losses,parameters=sum(p.numel() for p in model.parameters()),
        optimizer_steps=100,train_class_weights=weights.tolist(),anchor_centers=int(keep.sum()),
        initialized_exactly_to_teacher=True)


def run(root,out):
    import torch
    data,z,folds,teacher,protected=inputs(root);plan=read(out/'data_plan.json')
    if plan['protocol']!=PROTOCOL or read(out/'protocol.json')!=PROTOCOL or plan['folds']!=folds or plan['targets']!=data['y'].tolist():
        raise ValueError('Sealed residual protocol/rows differ')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Frozen prior artifact changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed residual code differs')
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for variant in VARIANTS:
            all_rows=[];all_p=[];all_base=[];per_group=[];guarantees=[]
            bounded=variant in ('bounded_mean_residual','bounded_motion_residual')
            mean_only=variant=='bounded_mean_residual'
            for ordinal,fold in enumerate(folds):
                tr=fold['training']['add_contrast_BJJ'];held=fold['held']
                old=teacher/'jobs'/str(seed)/'temporal_mean'/'add_contrast_BJJ'/str(ordinal);r=read(old/'receipt.json')
                if r['train_indices']!=tr or r['held_indices']!=held:raise ValueError('Teacher has different source split')
                for n,h in r['arrays'].items():
                    if sha(old/n)!=h:raise ValueError('Frozen teacher differs')
                weight=np.load(old/'weight.npy',allow_pickle=False);bias=np.load(old/'bias.npy',allow_pickle=False)
                base=data['x']['temporal_mean']@weight.T+bias
                base_pred=base[held].argmax(1)
                if not np.array_equal(base_pred,np.load(old/'predictions.npy')):raise ValueError('Teacher output replay differs')
                anchor=np.asarray([data['units'][i]['reference_set']=='old' for i in tr])&(base[tr].argmax(1)==data['y'][tr])
                job=out/'jobs'/str(seed)/variant/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                if (job/'receipt.json').exists():
                    record=read(job/'receipt.json')
                    if record['plan_sha256']!=sha(out/'data_plan.json') or record['train_indices']!=tr or record['held_indices']!=held:
                        raise ValueError('Residual checkpoint mapping differs')
                    for n,h in record['files'].items():
                        if sha(job/n)!=h:raise ValueError('Residual checkpoint file differs')
                    if variant=='frozen_teacher':logits=base[held];delta=np.zeros(len(held),np.float32)
                    else:
                        model=adapter(seed);model.load_state_dict(torch.load(job/'adapter.pt',map_location='cpu',weights_only=True),strict=True);model.eval()
                        zz=z[held].copy()
                        if mean_only:zz[:,512:]=0
                        with torch.no_grad():ll,dd=corrected_logits(torch.from_numpy(base[held]),model(torch.from_numpy(zz)),bounded)
                        logits=ll.numpy();delta=dd.numpy()
                    if not np.array_equal(logits,np.load(job/'logits.npy')) or not np.array_equal(delta,np.load(job/'delta.npy')):
                        raise ValueError('Saved residual forward replay differs')
                else:
                    if variant=='frozen_teacher':
                        logits=base[held];delta=np.zeros(len(held),np.float32);fitted=dict(optimizer_steps=0,parameters=0,anchor_centers=0)
                    else:
                        model,fitted=fit_adapter(z[tr],base[tr],data['y'][tr],anchor,seed,bounded,mean_only);model.eval()
                        zz=z[held].copy()
                        if mean_only:zz[:,512:]=0
                        with torch.no_grad():ll,dd=corrected_logits(torch.from_numpy(base[held]),model(torch.from_numpy(zz)),bounded)
                        logits=ll.numpy();delta=dd.numpy();torch.save(model.state_dict(),job/'adapter.pt');updates+=100
                    for name,a in [('logits.npy',logits),('delta.npy',delta),('predictions.npy',logits.argmax(1).astype(np.int64))]:save_array(job/name,a)
                    names=['logits.npy','delta.npy','predictions.npy']+(['adapter.pt'] if variant!='frozen_teacher' else [])
                    write(job/'receipt.json',dict(seed=seed,variant=variant,group=fold['group'],plan_sha256=sha(out/'data_plan.json'),
                        train_indices=tr,held_indices=held,teacher_receipt_sha256=sha(old/'receipt.json'),
                        files={n:sha(job/n) for n in names},encoder_updates=0,teacher_updates=0,independent_test=False,**fitted))
                pred=logits.argmax(1);margin=np.abs(base[held,1]-base[held,0]);protected_rows=margin>PROTOCOL['bound']
                if bounded and (np.any(np.abs(delta)>PROTOCOL['bound']+1e-7) or np.any(pred[protected_rows]!=base_pred[protected_rows])):
                    raise ValueError('Bounded decision-preservation invariant violated')
                guarantees.append(dict(group=fold['group'],bounded=bounded,large_margin_centers=int(protected_rows.sum()),
                    changed_large_margin_centers=int((pred[protected_rows]!=base_pred[protected_rows]).sum()),max_abs_correction=float(np.abs(delta).max())))
                all_rows.extend(held);all_p.extend(pred.tolist());all_base.extend(base_pred.tolist())
                per_group.append(dict(group=fold['group'],scores=score(data,held,pred),transitions=transitions(data['y'][held],base_pred,pred)))
            scopes={}
            for scope,ref in [('all_BJJ',None),('old_primary','old'),('new_Strong','new'),('Cobrinha','contrast')]:
                pos=[j for j,i in enumerate(all_rows) if ref is None or data['units'][i]['reference_set']==ref]
                scopes[scope]=score(data,[all_rows[j] for j in pos],np.asarray(all_p)[pos])
            if variant=='frozen_teacher':
                previous=next(s for s in read(teacher/'comparison.json')['summaries'] if s['seed']==seed and s['arm']=='temporal_mean' and s['condition']=='add_contrast_BJJ')
                if scopes!=previous['scopes']:raise ValueError('Frozen champion scores changed')
            macro=[p['scores']['windows']['balanced_accuracy'] for p in per_group]
            summaries.append(dict(seed=seed,variant=variant,scopes=scopes,per_group=per_group,invariants=guarantees,
                transitions=transitions(data['y'][all_rows],all_base,all_p),
                group_macro_balanced_accuracy=float(np.mean([v for v in macro if v is not None]))))
            print(dict(seed=seed,variant=variant,balanced=scopes['all_BJJ']['windows']['balanced_accuracy'],
                specificity=scopes['all_BJJ']['windows']['specificity'],recall=scopes['all_BJJ']['windows']['positive_recall'],
                changes=summaries[-1]['transitions']),flush=True)
    total=sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json'))
    if total!=2700:raise ValueError('Residual optimizer accounting differs')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Prior input changed during residual training')
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,optimizer_steps_total=2700,
        trained_adapters=27,reused_teachers=9,encoder_updates=0,teacher_updates=0,
        BJJ_centers=216,BJJ_original_groups=3,independent_test=False,promoted_model=False,clinical_results=None))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=2700,teacher_updates=0),flush=True)


def report(out):
    result=read(out/'comparison.json');lines=['# 기존 판단 보존형 보정 모듈 v47','',
        '기존 v43 프레임 평균 기준 모델을 그대로 고정하고 0 초기화 보정부를 붙였다. 같은 원본 그룹 제외와 같은 답지를 사용했다.',
        '기존 logits에 작은 scalar margin 보정을 더하며 제한형 조건은 절댓값 0.5 이내로 제한했다. 이는 임상 확률이나 안전 임계값이 아니다.',
        '27개 보정부를 2,700회 업데이트했고 기존 분류기·인코더 업데이트는 0회다. 새 영상/사람 답지/인코더 추론은 추가하지 않았다.','',
        '| 조건 | 균형 정확도 평균 | 범위 | 비파지 특이도 | 파지 재현율 | 그룹 평균 균형 정확도 | 수정한 오류 평균 | 새로 만든 오류 평균 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for variant in VARIANTS:
        rows=[r for r in result['summaries'] if r['variant']==variant]
        b=[r['scopes']['all_BJJ']['windows']['balanced_accuracy'] for r in rows]
        values=[np.mean([r['scopes']['all_BJJ']['windows'][k] for r in rows]) for k in ('specificity','positive_recall')]
        macro=np.mean([r['group_macro_balanced_accuracy'] for r in rows]);fixed=np.mean([r['transitions']['fixed_errors'] for r in rows]);added=np.mean([r['transitions']['introduced_errors'] for r in rows])
        lines.append(f'| {variant} | {np.mean(b):.4f} | {min(b):.4f}~{max(b):.4f} | '+
            ' | '.join(f'{v:.4f}' for v in values)+f' | {macro:.4f} | {fixed:.2f} | {added:.2f} |')
    lines+=['','## 보존 범위','',
        '- 초기 보정값 0일 때 기준 logits와 정확히 동일한 것을 검사했다. 보정부를 끄면 원래 기준으로 돌아간다.',
        '- 제한형에서는 기존 margin 절댓값이 0.5보다 큰 중심의 판단이 변하지 않는 것을 검사했다. '
        '그 판단이 옳다는 보증이 아니며 기존의 큰 margin 오류도 보존될 수 있다.',
        '- 변경된 작은 margin 중심에는 개선과 악화가 모두 가능하다. 전체 및 그룹별 수정 오류/새 오류를 함께 보존했다.',
        '- 보존 손실은 학습 그룹의 기존 자료 중 teacher가 사람 답지와 일치한 중심에만 사용했다. held 답지는 보존 마스크나 학습에 쓰지 않았다.',
        '- mean-only 대 motion 조건은 같은 보정부 용량을 사용했다. 앞뒤 특징 평균 차이는 학습된 관절 추적이나 3D 회전 토크가 아니다.',
        '- 기존/제한 없는 보정/제한형 비교에는 보정 한도와 보존 손실의 효과가 함께 들어간다. 각 요인의 인과 효과를 분리한 실험은 아니다.',
        '- 원본 그룹 3개와 AI 후보에 노출된 검토자 1의 답지다. 독립 우월성 또는 부상 예방 효과를 주장하지 않는다.','',
        '## 문헌과 관계','',
        '- [Learning without Forgetting](https://arxiv.org/abs/1606.09282): 기존 출력 보존의 아이디어 참고. 이번은 같은 2-class 자료와 동결 teacher를 사용하는 보정 실험으로 LwF 재현이 아니다.',
        '- [ReZero](https://arxiv.org/abs/2003.04887): 0 시작 잔차 발상 참고. 이번은 scalar logit 보정부이며 해당 논문의 깊은 네트워크 구조를 재현하지 않았다.','']
    p=out/'report.md';content='\n'.join(lines)
    if p.exists() and p.read_text(encoding='utf-8')!=content:raise ValueError('Frozen residual report differs')
    if not p.exists():p.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={p.name:sha(p) for p in (out/'comparison.json',out/'protocol.json',out/'data_plan.json',p)},
        annotation_writes=0,optimizer_steps_total=2700,teacher_updates=0,independent_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('prepare','run','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.action=='report':report(a.output)
    else:{'prepare':prepare,'run':run}[a.action](a.root,a.output)
