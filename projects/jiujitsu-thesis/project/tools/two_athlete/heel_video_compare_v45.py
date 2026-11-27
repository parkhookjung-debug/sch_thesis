"""Source-held video-encoder comparison with explicit temporal perturbation controls."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import class_weights,PROTOCOL as BASE_PROTOCOL
from heel_contrast_ablation_v43 import load,score
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_video_prepare_v45 import VARIANTS,SETTINGS

PROTOCOL=dict(BASE_PROTOCOL,schema='heel-video-comparison-v45',variants=list(VARIANTS),
    training_condition='v43 add_contrast_BJJ',auxiliary_training=False,threshold_tuning=False,
    model_selection=False,promoted_model=False,clinical_results=None,independent_test=False,
    head_dimensions=SETTINGS['head_dimensions'],
    same_capacity_scope='ordered/reversed/static MViT controls; frame/R3D also share 512 dimensions',
    interpretation='pretraining, architecture, input resolution and head capacity differ across encoders',
    order_sensitive_encoder=True,encoder_updates=0,calibrated=False,real_time_warning=False)


def fit_head(train_x,y,held_x,seed):
    import torch
    train_x=np.asarray(train_x,np.float32);held_x=np.asarray(held_x,np.float32);y=np.asarray(y)
    if train_x.ndim!=2 or held_x.ndim!=2 or train_x.shape[1]!=held_x.shape[1] or train_x.shape[1] not in (512,768):
        raise ValueError('Matched video feature dimensions required')
    if len(train_x)!=len(y) or not np.isfinite(train_x).all() or not np.isfinite(held_x).all():
        raise ValueError('Finite corresponding training rows required')
    weights=class_weights(y)
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    model=torch.nn.Linear(train_x.shape[1],2);x=torch.from_numpy(train_x);yy=torch.from_numpy(y.astype(np.int64))
    held=torch.from_numpy(held_x);ww=torch.from_numpy(weights)
    initial=hashlib.sha256(model.weight.detach().numpy().tobytes()+model.bias.detach().numpy().tobytes()).hexdigest()
    with torch.no_grad():initial_loss=float(torch.nn.functional.cross_entropy(model(x),yy,weight=ww))
    optimizer=torch.optim.Adam(model.parameters(),lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(model(x),yy,weight=ww)
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised loss')
        loss.backward();optimizer.step()
    with torch.no_grad():logits=model(held).numpy().copy();final_loss=float(torch.nn.functional.cross_entropy(model(x),yy,weight=ww))
    return dict(weight=model.weight.detach().numpy().copy(),bias=model.bias.detach().numpy().copy(),
        logits=logits,predictions=logits.argmax(1).astype(np.int64),initial_sha256=initial,
        initial_loss=initial_loss,final_loss=final_loss,train_class_weights=weights.tolist(),
        parameters=sum(p.numel() for p in model.parameters()),steps=PROTOCOL['steps'])


def video_rows(a,indices,total,dim):
    a=np.asarray(a)
    if a.shape!=(len(indices),dim) or not np.isfinite(a).all() or len(set(indices))!=len(indices):
        raise ValueError('Finite unique native video feature mapping required')
    if any(type(i) is not int or not 0<=i<total for i in indices):raise ValueError('Video row outside fixed schedule')
    result=np.zeros((total,dim),dtype=np.float32);result[indices]=a
    return result


def inputs(root,out):
    data=load(root);method=read(out/'method_plan.json');receipt=read(out/'feature_receipt.json')
    if receipt['inference_plan_sha256']!=sha(out/'inference_plan.json'):raise ValueError('Video inference identity differs')
    indices=[t['index'] for t in method['tasks']]
    if indices!=[i for i,u in enumerate(data['units']) if u['domain']=='BJJ']:raise ValueError('Exact BJJ schedule required')
    for p,h in method['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Prior answer or model changed')
    for n,h in method['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed method code differs')
    x=dict(frame_mean=data['x']['temporal_mean'])
    for variant in VARIANTS[1:]:
        row=receipt['variants'][variant];path=out/(variant+'.npy')
        if sha(path)!=row['array_sha256']:raise ValueError('Frozen video features differ')
        x[variant]=video_rows(np.load(path,allow_pickle=False),indices,len(data['units']),PROTOCOL['head_dimensions'][variant])
    baseline=root/'data/derived/two_athlete/heel_contrast_ablation_v43'
    folds=read(baseline/'data_plan.json')['folds']
    if {i for f in folds for i in f['held']}!=set(indices):raise ValueError('Frozen fold scope differs')
    return data,x,folds,baseline


def prepare(root,out):
    data,x,folds,baseline=inputs(root,out)
    write(out/'comparison_protocol.json',PROTOCOL)
    protected=dict(read(out/'method_plan.json')['protected'])
    for p in (out/'method_plan.json',out/'feature_receipt.json',out/'inference_plan.json'):
        protected[str(p.resolve())]=sha(p)
    for v in VARIANTS[1:]:protected[str((out/(v+'.npy')).resolve())]=sha(out/(v+'.npy'))
    write(out/'comparison_plan.json',dict(protocol=PROTOCOL,folds=folds,targets=data['y'].tolist(),
        protected=protected,code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('heel_video_compare_v45.py','heel_contrast_ablation_v43.py','heel_balanced_repeat_v37.py')},
        jobs=45,expected_optimizer_steps=3600,BJJ_centers=216,independent_test=False))
    print(dict(prepared=True,jobs=45,expected_optimizer_steps=3600),flush=True)


def run(root,out):
    data,x,folds,baseline=inputs(root,out);plan=read(out/'comparison_plan.json')
    if plan['protocol']!=PROTOCOL or read(out/'comparison_protocol.json')!=PROTOCOL or plan['folds']!=folds or plan['targets']!=data['y'].tolist():
        raise ValueError('Frozen comparison protocol differs')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Protected experiment input changed')
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed comparison code differs')
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for variant in VARIANTS:
            all_rows=[];all_p=[];per_group=[]
            for ordinal,fold in enumerate(folds):
                train=fold['training']['add_contrast_BJJ'];held=fold['held']
                reference_job=baseline/'jobs'/str(seed)/'temporal_mean'/'add_contrast_BJJ'/str(ordinal)
                reference=read(reference_job/'receipt.json')
                if reference['train_indices']!=train or reference['held_indices']!=held:raise ValueError('Matched baseline rows differ')
                job=out/'jobs'/str(seed)/variant/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                if (job/'receipt.json').exists():
                    record=read(job/'receipt.json')
                    if record['plan_sha256']!=sha(out/'comparison_plan.json') or record['train_indices']!=train or record['held_indices']!=held:
                        raise ValueError('Checkpoint identity differs')
                    for n,h in record['arrays'].items():
                        if sha(job/n)!=h:raise ValueError('Checkpoint array changed')
                    pred=np.load(job/'predictions.npy',allow_pickle=False)
                else:
                    if variant=='frame_mean':
                        weight=np.load(reference_job/'weight.npy',allow_pickle=False);bias=np.load(reference_job/'bias.npy',allow_pickle=False)
                        logits=x[variant][held]@weight.T+bias;pred=logits.argmax(1).astype(np.int64)
                        if not np.array_equal(pred,np.load(reference_job/'predictions.npy',allow_pickle=False)):
                            raise ValueError('Frame-mean baseline failed exact replay')
                        fitted=dict(weight=weight,bias=bias,logits=logits,predictions=pred,
                            initial_sha256=reference['initial_sha256'],initial_loss=reference['initial_loss'],
                            final_loss=reference['final_loss'],train_class_weights=reference['train_class_weights'],parameters=1026,steps=0)
                    else:
                        fitted=fit_head(x[variant][train],data['y'][train],x[variant][held],seed)
                        pred=fitted['predictions'];updates+=fitted['steps']
                        if variant=='r3d_ordered' and fitted['initial_sha256']!=reference['initial_sha256']:
                            raise ValueError('512-dimensional paired initialization differs')
                        if variant.startswith('mvit_') and variant!='mvit_ordered':
                            first=read(out/'jobs'/str(seed)/'mvit_ordered'/str(ordinal)/'receipt.json')
                            if fitted['initial_sha256']!=first['initial_sha256']:raise ValueError('MViT controls are not paired')
                    names=('weight.npy','bias.npy','logits.npy','predictions.npy')
                    for n in names:save_array(job/n,fitted[n[:-4]])
                    write(job/'receipt.json',dict(seed=seed,variant=variant,group=fold['group'],train_indices=train,held_indices=held,
                        plan_sha256=sha(out/'comparison_plan.json'),arrays={n:sha(job/n) for n in names},
                        initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                        train_class_weights=fitted['train_class_weights'],parameters=fitted['parameters'],optimizer_steps=fitted['steps'],
                        encoder_updates=0,independent_test=False))
                all_rows.extend(held);all_p.extend(pred.tolist());per_group.append(dict(group=fold['group'],scores=score(data,held,pred)))
            scopes={}
            for scope,ref in [('all_BJJ',None),('old_primary','old'),('new_Strong','new'),('Cobrinha','contrast')]:
                pos=[j for j,i in enumerate(all_rows) if ref is None or data['units'][i]['reference_set']==ref]
                scopes[scope]=score(data,[all_rows[j] for j in pos],np.asarray(all_p)[pos])
            if variant=='frame_mean':
                previous=next(r for r in read(baseline/'comparison.json')['summaries'] if r['seed']==seed and r['arm']=='temporal_mean' and r['condition']=='add_contrast_BJJ')
                if scopes!=previous['scopes'] or per_group!=previous['per_group']:raise ValueError('Fixed-scope baseline scores differ')
            macro=[g['scores']['windows']['balanced_accuracy'] for g in per_group]
            summaries.append(dict(seed=seed,variant=variant,scopes=scopes,per_group=per_group,
                group_macro_balanced_accuracy=float(np.mean([v for v in macro if v is not None]))))
            print(dict(seed=seed,variant=variant,balanced=scopes['all_BJJ']['windows']['balanced_accuracy'],
                specificity=scopes['all_BJJ']['windows']['specificity'],recall=scopes['all_BJJ']['windows']['positive_recall']),flush=True)
    total=sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json'))
    if total!=3600:raise ValueError('Optimizer accounting differs')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Original input changed during fitting')
    write(out/'comparison.json',dict(schema='heel-video-results-v45',protocol=PROTOCOL,summaries=summaries,
        trained_heads=36,reused_heads=9,optimizer_steps_total=total,encoder_updates=0,
        BJJ_original_groups=3,BJJ_centers=216,independent_test=False,promoted_model=False,clinical_results=None))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    result=read(out/'comparison.json');features=read(out/'feature_receipt.json')
    lines=['# 사전학습 영상 인코더 비교 v45','','같은 216개 BJJ 중심과 16프레임 창, 같은 원본 그룹 제외, 같은 답지 및 시드를 사용했다. '
        '프레임 평균을 재현하고 R3D18과 MViTv2-S 영상 특징의 분류기를 비교했다.','',
        '새 분류기 36개, 기준 분류기 재사용 9개, 실제 optimizer 업데이트 3,600회다. 영상 인코더를 BJJ로 미세조정하지는 않았다.',
        f"고정 영상 인코더의 실제 입력은 재현 검사 포함 {features['actual_encoder_examples']}개이며 인코더 업데이트는 0회다.",'',
        '## 고정 범위 결과','',
        '| 특징 | 균형 정확도 | 비파지 특이도 | 파지 재현율 | 그룹 평균 균형 정확도 | 오탐 시간(초) |',
        '|---|---:|---:|---:|---:|---:|']
    for v in VARIANTS:
        rows=[r for r in result['summaries'] if r['variant']==v]
        values=[np.mean([r['scopes']['all_BJJ']['windows'][k] for r in rows]) for k in ('balanced_accuracy','specificity','positive_recall')]
        macro=np.mean([r['group_macro_balanced_accuracy'] for r in rows]);fp=np.mean([r['scopes']['all_BJJ']['aggregate']['duration_counts']['fp_s'] for r in rows])
        lines.append(f'| {v} | '+' | '.join(f'{x:.4f}' for x in values)+f' | {macro:.4f} | {fp:.3f} |')
    lines+=['','## 원본 범위별 균형 정확도','',
        '| 특징 | 기존 | Strong 신규 | Cobrinha |','|---|---:|---:|---:|']
    for v in VARIANTS:
        rows=[r for r in result['summaries'] if r['variant']==v]
        values=[np.mean([r['scopes'][scope]['windows']['balanced_accuracy'] for r in rows]) for scope in ('old_primary','new_Strong','Cobrinha')]
        lines.append(f'| {v} | '+' | '.join(f'{x:.4f}' for x in values)+' |')
    lines+=['','## 해석 조건','',
        '- 프레임 평균과 R3D18은 512차원/1,026 분류기 파라미터, MViT 세 조건은 768차원/1,538 분류기 파라미터다. '
        '다른 사전학습 데이터·인코더·해상도·용량이므로 인코더 간 차이를 움직임 순서 효과 하나로 단정하지 않는다.',
        '- MViT 정순/역순/중심 프레임 반복은 같은 인코더, 차원, 초기화를 사용하며 각각 그 조건으로 학습·평가한다. '
        '역순이나 반복 입력이 분포를 바꾸므로 순서 민감도 비교이지 인과적 증명은 아니다.',
        '- 전체 장면을 보존하는 letterbox를 적용했다. 공식 resize/center-crop과 다르며 약 12.5Hz/1.28초 창도 공식 7.5Hz 평가 레시피와 다르다.',
        '- 세 원본 그룹뿐이며 Penco 그룹의 비파지 중심은 1개라 그룹 특이도가 매우 불안정하다. 중심 수와 시드는 독립 사례 수가 아니다.',
        '- 검토자 1의 AI 보조 개발용 답지를 재사용했다. 독립·맹검 성능 확증 또는 전문가 간 합의 결과가 아니다.',
        '- 어느 모델도 안전 경고로 승격하지 않았고 관절 소유자·회전 토크·실제 부상·탭·해제 및 실시간 성능은 미평가다.','',
        '## 자료 출처','',
        '- [MViTv2, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Li_MViTv2_Improved_Multiscale_Vision_Transformers_for_Classification_and_Detection_CVPR_2022_paper.html): 영상 Transformer의 근거 논문.',
        '- [Torchvision MViTv2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.mvit_v2_s.html): 공개 Kinetics400 가중치. 실행에는 설치된 torchvision 0.26.0의 코드·전처리 정보를 따로 기록했다.','']
    p=out/'report.md';content='\n'.join(lines)
    if p.exists() and p.read_text(encoding='utf-8')!=content:raise ValueError('Frozen report differs')
    if not p.exists():p.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={p.name:sha(p) for p in (out/'comparison.json',out/'comparison_protocol.json',out/'comparison_plan.json',p)},
        annotation_writes=0,optimizer_steps_total=3600,encoder_updates=0,independent_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('prepare','run','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='report':report(a.output)
    else:{'prepare':prepare,'run':run}[a.action](a.root,a.output)
