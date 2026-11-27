"""Frozen video teachers with bounded, missing-safe interaction auxiliaries."""
import argparse
from pathlib import Path
import numpy as np
from heel_interaction_features_v67 import METHOD, NAMES, window, standardize_fit, transform
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_data_ablation_v40 import verify
from heel_contact_control_compare_v65 import load as base_load
from heel_source_ablation_v52 import forward
from heel_balanced_repeat_v37 import class_weights
from heel_dino_rank_v61 import split_check,scope_scores
from heel_contrast_ablation_v43 import score
from heel_source_balance_v53 import diagnostics
from heel_binary_core_v36 import metrics

TEACHERS=('global_baseline','contact_roi')
MODES=('teacher','quality_only','interaction')
PROTOCOL=dict(schema='heel-masked-interaction-residual-v67',teachers=list(TEACHERS),modes=list(MODES),
    seeds=[2701,2702,2703],features=METHOD,auxiliary_dimensions=203,auxiliary_parameters=204,
    init='zero residual; exact frozen teacher logits at step zero',steps=100,lr=.01,weight_decay=.01,
    margin_bound=.5,update='teacher logits + [-delta/2,delta/2]; delta=.5*tanh(aux); gated by pair availability',
    missing='exact teacher LOGIT and prediction fallback, not just feature fallback',
    normalization='training observed values only; mean/std with std floor .1; observed standardized values clipped +/-5',
    quality_control='same 203D linear/204 params; spatial/bend values zero; same observed counts, masks and availability',
    teacher_updates=0,encoder_updates=0,new_pose_examples=0,annotation_writes=0,
    expected_new_auxiliaries=96,expected_reused_teachers=48,expected_scored_jobs=144,expected_updates=9600,
    primary='whole held-source macro BA plus new350 recall/specificity; interaction vs quality-only and own frozen teacher',
    source_split='same eight complete operational source exclusions, targets and training indices',
    selection='exploratory follow-up; no held-label threshold tuning, no production promotion',
    independent_test=False,offline_future_context=True,physical_owner_accuracy=None,clinical_results=None,
    references=['https://arxiv.org/abs/2208.06174',
        'https://openaccess.thecvf.com/content/CVPR2022/html/Duan_Revisiting_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html'],
    official_paper_reproduction=False)


def auxiliary_forward(z,base,available,w,b):
    import torch
    z=np.asarray(z,np.float32); base=np.asarray(base,np.float32); available=np.asarray(available)
    w=np.asarray(w,np.float32); b=np.asarray(b,np.float32)
    if z.ndim!=2 or z.shape[1]!=203 or base.shape!=(len(z),2) or available.shape!=(len(z),) or available.dtype!=bool or w.shape!=(1,203) or b.shape!=(1,) or not all(np.isfinite(a).all() for a in (z,base,w,b)):
        raise ValueError('Finite matching auxiliary inputs required')
    torch.set_num_threads(1)
    with torch.no_grad():
        delta=.5*torch.tanh(torch.nn.functional.linear(torch.from_numpy(z),torch.from_numpy(w),torch.from_numpy(b)))
        delta*=torch.from_numpy(available.astype(np.float32))[:,None]
        logits=torch.from_numpy(base)+torch.cat((-delta/2,delta/2),dim=1)
    result=logits.numpy().copy(); result[~available]=base[~available]
    return result


def fit(z,y,base,available,held,held_base,held_available):
    import torch
    y=np.asarray(y); cw=class_weights(y)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    model=torch.nn.Linear(203,1)
    with torch.no_grad(): model.weight.zero_(); model.bias.zero_()
    xx=torch.from_numpy(np.asarray(z,np.float32)); bb=torch.from_numpy(np.asarray(base,np.float32))
    aa=torch.from_numpy(np.asarray(available,np.float32))[:,None]
    yy=torch.from_numpy(y.astype(np.int64)); weights=torch.from_numpy(cw)
    def logits():
        delta=.5*torch.tanh(model(xx))*aa
        return bb+torch.cat((-delta/2,delta/2),dim=1)
    def loss(): return torch.nn.functional.cross_entropy(logits(),yy,weight=weights)
    with torch.no_grad():
        initial=float(loss())
        if not torch.equal(logits(),bb): raise ValueError('Initial teacher preservation differs')
    optimizer=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.01)
    for _ in range(100):
        optimizer.zero_grad(); value=loss()
        if not torch.isfinite(value): raise ValueError('Nonfinite auxiliary loss')
        value.backward(); optimizer.step()
    with torch.no_grad(): last=float(loss())
    w=model.weight.detach().numpy().copy(); b=model.bias.detach().numpy().copy()
    ll=auxiliary_forward(held,held_base,held_available,w,b)
    return dict(weight=w,bias=b,logits=ll,predictions=ll.argmax(1).astype(np.int64),
        initial_loss=initial,final_loss=last,class_weights=cw.tolist(),steps=100)


def preservation(y,teacher,ll,available):
    y=np.asarray(y); available=np.asarray(available); tp=np.asarray(teacher).argmax(1); pred=np.asarray(ll).argmax(1)
    missing=~available; locked=np.abs(teacher[:,1]-teacher[:,0])>.5
    if not np.array_equal(ll[missing],teacher[missing]) or not np.array_equal(pred[locked],tp[locked]): raise ValueError('Teacher preservation contract failed')
    changed=pred!=tp; known=np.isin(y,[0,1])
    return dict(changed_centers=int((changed&known).sum()),
        corrected=int((changed&known&(tp!=y)&(pred==y)).sum()),
        introduced=int((changed&known&(tp==y)&(pred!=y)).sum()),
        recovered_positive=int(((y==1)&(tp==0)&(pred==1)).sum()),
        lost_positive=int(((y==1)&(tp==1)&(pred==0)).sum()),
        removed_false_positive=int(((y==0)&(tp==1)&(pred==0)).sum()),
        added_false_positive=int(((y==0)&(tp==0)&(pred==1)).sum()),
        missing_exact_logit_fallback=int(missing.sum()),large_margin_predictions_preserved=int(locked.sum()))


def check(out):
    plan=read(out/'plan.json')
    if plan['protocol']!=PROTOCOL: raise ValueError('Sealed protocol changed')
    verify(plan['protected'])
    for n,h in plan['code'].items():
        if sha(Path(__file__).with_name(n))!=h: raise ValueError('Sealed phase code changed')
    return plan


def prepare(root,out):
    base=root/'data/derived/two_athlete'; data=base_load(root,base/'heel_contact_controls_v65/features')
    prior=base/'heel_wholebody_v66/deployment_receipt.json'
    protected=dict(data['protected'])
    for n,h in read(prior)['copied'].items(): protected[str(root/n)]=h
    protected[str(prior)]=sha(prior); verify(protected)
    out.mkdir(parents=True,exist_ok=True)
    tasks=read(base/'heel_contact_v64/features/method_plan.json')['tasks']
    if len(tasks)!=566: raise ValueError('Full scope required')
    source=base/'heel_contact_controls_v65/comparison'
    code={Path(p).name:h for p,h in protected.items() if Path(p).parent==Path(__file__).parent}
    for n in ('heel_interaction_features_v67.py','heel_interaction_compare_v67.py','test_heel_interaction_v67.py'):
        code[n]=sha(Path(__file__).with_name(n))
    protected={p:h for p,h in protected.items() if Path(p).parent!=Path(__file__).parent}
    write(out/'plan.json',dict(protocol=PROTOCOL,root=str(root),units=data['units'],targets=data['y'].tolist(),
        folds=data['folds'],tasks=tasks,teacher_source=str(source),protected=protected,code=code,
        feature_names=NAMES,geometry_plan_before_feature_extraction=True))
    check(out); rows=[]; masks=[]; available=[]; cached={}
    for i,t in enumerate(tasks):
        if t['index']!=i or t['key']!=data['units'][i]['reference_set']+'_'+data['units'][i]['key']: raise ValueError('Native row mapping differs')
        people=[]
        for j in (0,8,15):
            f=t['frames'][j]; path=base/'heel_contact_v64/features/pose_cache'/(f['image_sha256']+'.json')
            if f['image_sha256'] not in cached:
                r=read(path)
                if r['image_sha256']!=f['image_sha256']: raise ValueError('Pose/frame mapping differs')
                cached[f['image_sha256']]=r['people']
            people.append(cached[f['image_sha256']])
        x,m,a=window(people); rows.append(x); masks.append(m); available.append(a)
    x=np.stack(rows); observed=np.stack(masks); avail=np.asarray(available,bool)
    for n,a in (('geometry.npy',x),('observed.npy',observed),('available.npy',avail)): save_array(out/n,a)
    write(out/'feature_receipt.json',dict(plan_sha256=sha(out/'plan.json'),
        arrays={n:sha(out/n) for n in ('geometry.npy','observed.npy','available.npy')},
        available_windows=int(avail.sum()),missing_windows=int((~avail).sum()),unique_reused_pose_frames=len(cached),
        new_pose_frames=0,label_inputs=False,physical_owner_accuracy=None))
    print(dict(prepared=True,available_windows=int(avail.sum()),missing_windows=int((~avail).sum()),new_pose_frames=0),flush=True)


def load(root,out):
    plan=check(out); receipt=read(out/'feature_receipt.json')
    if receipt['plan_sha256']!=sha(out/'plan.json'): raise ValueError('Feature identity changed')
    for n,h in receipt['arrays'].items():
        if sha(out/n)!=h: raise ValueError('Frozen geometry changed')
    data=base_load(root,root/'data/derived/two_athlete/heel_contact_controls_v65/features')
    if any(plan[k]!=v for k,v in (('units',data['units']),('targets',data['y'].tolist()),('folds',data['folds']))): raise ValueError('Data scope changed')
    arrays=[np.load(out/n,allow_pickle=False) for n in ('geometry.npy','observed.npy','available.npy')]
    return plan,data,*arrays


def run(root,out):
    plan,data,x,observed,available=load(root,out); source=Path(plan['teacher_source']); summaries=[]; updates=0
    for seed in PROTOCOL['seeds']:
        for teacher in TEACHERS:
            for mode in MODES:
                groups=[]; rows=[]; predictions=[]; preservation_rows=[]
                for ordinal,fold in enumerate(data['folds']):
                    split_check(data['units'],data['y'],fold)
                    tr=fold['training']['add_submitted_candidates']; held=fold['held']
                    old=source/'jobs'/str(seed)/teacher/str(ordinal); r=read(old/'receipt.json')
                    if r['held_indices']!=held or r['train_indices']!=tr or r['group']!=fold['group']: raise ValueError('Teacher split differs')
                    for n,h in r['arrays'].items():
                        if sha(old/n)!=h: raise ValueError('Frozen teacher changed')
                    base_w=np.load(old/'weight.npy',allow_pickle=False); base_b=np.load(old/'bias.npy',allow_pickle=False)
                    base_tr=forward(data['features'][teacher][tr],base_w,base_b); base_held=forward(data['features'][teacher][held],base_w,base_b)
                    if not np.array_equal(base_held,np.load(old/'logits.npy',allow_pickle=False)): raise ValueError('Exact teacher replay differs')
                    job=out/'jobs'/str(seed)/teacher/mode/str(ordinal); job.mkdir(parents=True,exist_ok=True)
                    identity=dict(plan_sha256=sha(out/'plan.json'),seed=seed,teacher=teacher,mode=mode,group=fold['group'],
                        train_indices=tr,held_indices=held,teacher_receipt_sha256=sha(old/'receipt.json'))
                    if not (job/'receipt.json').exists():
                        mean,scale=standardize_fit(x[tr],observed[tr],available[tr])
                        save_array(job/'mean.npy',mean); save_array(job/'scale.npy',scale)
                        if mode=='teacher':
                            fitted=dict(weight=np.zeros((1,203),np.float32),bias=np.zeros(1,np.float32),logits=base_held,
                                predictions=base_held.argmax(1).astype(np.int64),steps=0,initial_loss=None,final_loss=None,class_weights=None)
                        else:
                            z=transform(x[tr],observed[tr],available[tr],mean,scale,mode)
                            h=transform(x[held],observed[held],available[held],mean,scale,mode)
                            fitted=fit(z,data['y'][tr],base_tr,available[tr],h,base_held,available[held]); updates+=100
                        for n in ('weight','bias','logits','predictions'): save_array(job/(n+'.npy'),fitted[n])
                        write(job/'receipt.json',dict(**identity,arrays={n:sha(job/n) for n in ('mean.npy','scale.npy','weight.npy','bias.npy','logits.npy','predictions.npy')},
                            optimizer_steps=fitted['steps'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                            train_class_weights=fitted['class_weights'],teacher_updates=0,encoder_updates=0,annotation_writes=0))
                    jr=read(job/'receipt.json')
                    if any(jr[k]!=v for k,v in identity.items()) or any(sha(job/n)!=h for n,h in jr['arrays'].items()): raise ValueError('Auxiliary cache differs')
                    mean=np.load(job/'mean.npy',allow_pickle=False); scale=np.load(job/'scale.npy',allow_pickle=False)
                    actual_mean,actual_scale=standardize_fit(x[tr],observed[tr],available[tr])
                    if not np.array_equal(mean,actual_mean) or not np.array_equal(scale,actual_scale): raise ValueError('Train-only standardization replay differs')
                    if mode=='teacher': ll=base_held
                    else:
                        h=transform(x[held],observed[held],available[held],mean,scale,mode)
                        ll=auxiliary_forward(h,base_held,available[held],np.load(job/'weight.npy',allow_pickle=False),np.load(job/'bias.npy',allow_pickle=False))
                    pred=ll.argmax(1).astype(np.int64)
                    if not np.array_equal(ll,np.load(job/'logits.npy',allow_pickle=False)) or not np.array_equal(pred,np.load(job/'predictions.npy',allow_pickle=False)): raise ValueError('Exact auxiliary replay differs')
                    p=preservation(data['y'][held],base_held,ll,available[held]); preservation_rows.append(dict(group=fold['group'],**p))
                    groups.append(dict(group=fold['group'],cohort=data['units'][held[0]]['cohort'],scores=score(data,held,pred),diagnostic=diagnostics(data['y'][held],ll)))
                    rows+=held; predictions+=pred.tolist()
                if sorted(rows)!=list(range(566)): raise ValueError('Complete held scope required')
                scopes=scope_scores(data,rows,predictions,groups)
                summaries.append(dict(seed=seed,teacher=teacher,mode=mode,condition=teacher+'_'+mode,groups=groups,scopes=scopes,preservation=preservation_rows))
                print(dict(seed=seed,teacher=teacher,mode=mode,macro=scopes['all566']['group_macro_balanced_accuracy'],
                    new_recall=scopes['new350']['windows']['positive_recall'],new_specificity=scopes['new350']['windows']['specificity']),flush=True)
    jobs=list((out/'jobs').rglob('receipt.json')); total=sum(read(p)['optimizer_steps'] for p in jobs)
    if len(jobs)!=144 or total!=9600: raise ValueError('Update accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,available_windows=int(available.sum()),
        missing_windows=int((~available).sum()),new_auxiliaries=96,reused_teachers=48,optimizer_steps_total=9600,
        teacher_updates=0,encoder_updates=0,new_pose_frames=0,annotation_writes=0,production_model_modified=False,independent_test=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    result=read(out/'comparison.json'); lines=['# 상체-하체 상호작용 보조 신호 v67','',
        '원래 단일 카메라 하체 관절기 연구의 동작 인식 단계다. 실제 관절 소유자 추적, 회전 토크, 부상 확률 또는 예방 효과의 검증이 아니다.',
        f"기존 포즈 재사용, 전체 566창 중 두 인물/몸통 관계 가용 {result['available_windows']}, 기존 로짓 그대로 유지 {result['missing_windows']}.",'',
        '## 방법','',
        '- 전신 몸통 기준으로 두 후보의 손목-발목/팔꿈치-발목/손목-무릎/무릎-무릎/발목-발목 상대 거리와 2D 굴곡 형태를 요약한다.',
        '- 후보 순서 교환에 불변인 관계 요약을 쓰지만 선수 ID와 좌우 소유자를 해결한 것은 아니다. 실제 관절 각속도 대신 세 anchor의 집합 요약 변화만 사용한다.',
        '- 기존 VideoMAE 전체/접촉 후보 인코더와 분류기를 고정하고 0 초기화된 204파라미터 보정기만 학습한다. 원래 모델의 logits margin 변화는 +/-0.5 이내다.',
        '- 포즈가 불충분한 창은 기존 logits와 예측을 정확히 유지한다. 기존 margin 절댓값이 0.5를 넘는 창의 분류도 유지한다. 잘못된 기존 판단 역시 유지될 수 있다.',
        '- quality_only 대조는 같은 용량, observation masks, 관측 비율을 사용하되 공간 거리와 굴곡 형태 값은 0이다. 가용성 패턴 자체가 신호일 수 있어 이를 분리해 비교한다.',
        '- 정규화 평균/표준편차는 해당 학습 출처의 관측값만 사용한다. 평가 답지/평균을 학습·설정 선택에 쓰지 않는다.',
        '- 같은 8개 출처 전체 제외, 답지, 시드 3개, 100회 업데이트다. 분류기 continuation, 다른 답지, 새 영상/포즈/인코더 추론은 없다. 미래 문맥이 포함된 오프라인 비교다.','',
        '## 시드 3개 평균','',
        '| 범위 | 기준 | 보조 입력 | 균형 정확도 | 출처 평균 | 파지 재현율 | 비파지 특이도 | 단일 출력 출처 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('all566','new350','old216'):
        for teacher in TEACHERS:
            for mode in MODES:
                ss=[r['scopes'][scope] for r in result['summaries'] if r['teacher']==teacher and r['mode']==mode]
                vals=[np.mean([s['windows'][k] for s in ss]) for k in ('balanced_accuracy','positive_recall','specificity')]
                macro=np.mean([s['group_macro_balanced_accuracy'] for s in ss]); const=np.mean([s['constant_both_class_groups'] for s in ss])
                lines.append(f'| {scope} | {teacher} | {mode} | {100*vals[0]:.2f}% | {100*macro:.2f}% | {100*vals[1]:.2f}% | {100*vals[2]:.2f}% | {const:.2f} |')
    lines+=['','## 기존 판단 대비 변화: 시드 2701','',
        '| 기준 | 입력 | 수정 후 맞음 | 새 오류 | 양성 회복 | 양성 손실 | 오탐 감소 | 오탐 추가 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in result['summaries']:
        if r['seed']!=2701: continue
        fields=('corrected','introduced','recovered_positive','lost_positive','removed_false_positive','added_false_positive')
        counts=[sum(p[k] for p in r['preservation']) for k in fields]
        lines.append(f"| {r['teacher']} | {r['mode']} | "+' | '.join(str(v) for v in counts)+' |')
    lines+=['','## 해석 / Interpretation','',
        'Interaction superiority requires actual comparison to its own teacher AND the availability-only control. A higher isolated metric or training fit is not proof of better risk detection.',
        'Source macro can be sensitive to the Battle source with only one negative center. All sources remain in the primary evaluation.',
        'These are repeatedly used development videos with overlapping windows and one AI-assisted reviewer. Neither folds nor seeds establish independent sessions or expert consensus.',
        'The two-person relation idea references [2P-GCN](https://arxiv.org/abs/2208.06174); RGB/pose complementarity references [PoseC3D](https://openaccess.thecvf.com/content/CVPR2022/html/Duan_Revisiting_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html).',
        'This is a small explicit geometric auxiliary, NOT a GNN, heatmap-volume network, pretrained PoseC3D, or reproduction of those papers.',
        'No automatic label correction, model promotion, physical owner truth, true axial rotation/torque, injury probability, tap-release latency or real-time safety claim.','']
    text='\n'.join(lines); p=out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8')!=text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('plan.json','feature_receipt.json','comparison.json','report.md')},
        optimizer_steps_total=9600,new_auxiliaries=96,teacher_updates=0,annotation_writes=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True); p.add_argument('--action',choices=('prepare','run','report'),required=True)
    a=p.parse_args(); report(a.output) if a.action=='report' else {'prepare':prepare,'run':run}[a.action](a.root,a.output)
