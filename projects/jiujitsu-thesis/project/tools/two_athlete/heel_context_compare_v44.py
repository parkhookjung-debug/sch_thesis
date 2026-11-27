"""Matched source-held heads for global versus geometric context RGB features."""
import argparse
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import fit,PROTOCOL as BASE_PROTOCOL
from heel_binary_core_v36 import ARMS
from heel_contrast_ablation_v43 import load,score
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write

VARIANTS=('global_scene','interaction_context','global_context_mean')
PROTOCOL=dict(BASE_PROTOCOL,schema='heel-context-comparison-v44',variants=list(VARIANTS),
    training_condition='v43 add_contrast_BJJ',auxiliary_training=False,feature_dim=512,
    head_parameters=1026,source_groups=3,primary_centers=216,geometry_rule='unchanged v41 region gate',
    threshold_tuning=False,model_selection=False,promoted_model=False,contact_accuracy=None,
    independent_test=False,clinical_results=None,relation_network_implemented=False)


def compose(global_x,crop_x,indices,mask,variant):
    global_x=np.asarray(global_x);crop_x=np.asarray(crop_x);mask=np.asarray(mask)
    if variant not in VARIANTS or global_x.ndim!=2 or global_x.shape[1]!=512 or crop_x.shape!=(len(indices),512):
        raise ValueError('Matched finite 512-dimensional features required')
    if mask.shape!=(len(indices),) or mask.dtype!=np.bool_ or len(set(indices))!=len(indices):
        raise ValueError('Unique crop mapping with boolean mask required')
    if any(type(i) is not int or not 0<=i<len(global_x) for i in indices):raise ValueError('Invalid global index')
    if not np.isfinite(global_x).all() or not np.isfinite(crop_x).all():raise ValueError('Nonfinite features')
    result=global_x.copy()
    if variant=='global_scene':return result
    for row,index in enumerate(indices):
        if not mask[row]:continue
        result[index]=crop_x[row] if variant=='interaction_context' else (global_x[index]+crop_x[row])*np.float32(.5)
    return result


def inputs(root,out):
    data=load(root);method=read(out/'method_plan.json');pose=read(out/'pose_receipt.json')
    features=read(out/'crop_feature_receipt.json')
    if pose['method_plan_sha256']!=sha(out/'method_plan.json') or features['regions_sha256']!=sha(out/'regions.json'):
        raise ValueError('Method/region identity differs')
    for name,h in features['arrays'].items():
        if sha(out/name)!=h:raise ValueError('Crop feature array differs')
    for name,h in method['code_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h:raise ValueError('Sealed method code differs')
    for p,h in method['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Protected prior input differs')
    indices=[t['index'] for t in method['tasks']]
    if indices!=[i for i,u in enumerate(data['units']) if u['domain']=='BJJ']:
        raise ValueError('Exactly the frozen BJJ centers required')
    mask=np.load(out/'crop_mask.npy',allow_pickle=False)
    crops=dict(single_frame=np.load(out/'crop_single.npy',allow_pickle=False),
               temporal_mean=np.load(out/'crop_temporal.npy',allow_pickle=False))
    x={variant:{arm:compose(data['x'][arm],crops[arm],indices,mask,variant) for arm in ARMS} for variant in VARIANTS}
    old=root/'data/derived/two_athlete/heel_contrast_ablation_v43'
    folds=read(old/'data_plan.json')['folds']
    if {i for f in folds for i in f['held']}!=set(indices):raise ValueError('Frozen fold coverage differs')
    return data,x,folds,old,mask


def prepare(root,out):
    data,x,folds,old,mask=inputs(root,out)
    write(out/'comparison_protocol.json',PROTOCOL)
    protected=dict(read(out/'method_plan.json')['protected'])
    for p in (out/'method_plan.json',out/'pose_receipt.json',out/'regions.json',out/'crop_feature_receipt.json',
              out/'crop_inference_plan.json',out/'crop_single.npy',out/'crop_temporal.npy',out/'crop_mask.npy'):
        protected[str(p.resolve())]=sha(p)
    write(out/'comparison_plan.json',dict(protocol=PROTOCOL,folds=folds,targets=data['y'].tolist(),
        protected=protected,code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('heel_context_compare_v44.py','heel_balanced_repeat_v37.py','heel_contrast_ablation_v43.py')},
        jobs=54,expected_optimizer_steps=3600,encoder_updates=0,independent_test=False))
    print(dict(prepared=True,jobs=54,crop_units=int(mask.sum()),expected_optimizer_steps=3600),flush=True)


def run(root,out):
    data,x,folds,old,mask=inputs(root,out)
    plan=read(out/'comparison_plan.json')
    if plan['protocol']!=PROTOCOL or read(out/'comparison_protocol.json')!=PROTOCOL or plan['folds']!=folds or plan['targets']!=data['y'].tolist():
        raise ValueError('Frozen comparison differs')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Comparison input differs')
    for name,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h:raise ValueError('Sealed comparison code differs')
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for arm in ARMS:
            for variant in VARIANTS:
                all_rows=[];all_p=[];per_group=[]
                for ordinal,fold in enumerate(folds):
                    train=fold['training']['add_contrast_BJJ'];held=fold['held']
                    baseline=old/'jobs'/str(seed)/arm/'add_contrast_BJJ'/str(ordinal)
                    reference=read(baseline/'receipt.json')
                    if reference['train_indices']!=train or reference['held_indices']!=held or reference['group']!=fold['group']:
                        raise ValueError('Matched baseline rows differ')
                    job=out/'jobs'/str(seed)/arm/variant/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                    if (job/'receipt.json').exists():
                        record=read(job/'receipt.json')
                        if record['plan_sha256']!=sha(out/'comparison_plan.json') or record['train_indices']!=train or record['held_indices']!=held:
                            raise ValueError('Checkpoint mapping differs')
                        for name,h in record['arrays'].items():
                            if sha(job/name)!=h:raise ValueError('Checkpoint array differs')
                        pred=np.load(job/'predictions.npy',allow_pickle=False)
                    else:
                        if variant=='global_scene':
                            weight=np.load(baseline/'weight.npy',allow_pickle=False);bias=np.load(baseline/'bias.npy',allow_pickle=False)
                            logits=x[variant][arm][held]@weight.T+bias;pred=logits.argmax(1).astype(np.int64)
                            if not np.array_equal(pred,np.load(baseline/'predictions.npy',allow_pickle=False)):
                                raise ValueError('Global reference failed exact replay')
                            fitted=dict(weight=weight,bias=bias,logits=logits,predictions=pred,steps=0,
                                initial_sha256=reference['initial_sha256'],initial_loss=reference['initial_loss'],
                                final_loss=reference['final_loss'],train_class_weights=reference['train_class_weights'])
                        else:
                            fitted=fit(x[variant][arm][train],data['y'][train],x[variant][arm][held],seed)
                            if fitted['initial_sha256']!=reference['initial_sha256']:
                                raise ValueError('Paired initialization differs')
                            pred=fitted['predictions'];updates+=fitted['steps']
                        arrays=('weight.npy','bias.npy','logits.npy','predictions.npy')
                        for name in arrays:save_array(job/name,fitted[name[:-4]])
                        write(job/'receipt.json',dict(seed=seed,arm=arm,variant=variant,group=fold['group'],
                            train_indices=train,held_indices=held,parameters=1026,plan_sha256=sha(out/'comparison_plan.json'),
                            arrays={n:sha(job/n) for n in arrays},optimizer_steps=fitted['steps'],
                            initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],
                            final_loss=fitted['final_loss'],train_class_weights=fitted['train_class_weights'],
                            reused_v43_head=variant=='global_scene',independent_test=False,encoder_updates=0))
                    all_rows.extend(held);all_p.extend(pred.tolist());per_group.append(dict(group=fold['group'],scores=score(data,held,pred)))
                scopes={}
                for scope,ref in [('all_BJJ',None),('old_primary','old'),('new_Strong','new'),('Cobrinha','contrast')]:
                    pos=[j for j,i in enumerate(all_rows) if ref is None or data['units'][i]['reference_set']==ref]
                    scopes[scope]=score(data,[all_rows[j] for j in pos],np.asarray(all_p)[pos])
                if variant=='global_scene':
                    previous=next(r for r in read(old/'comparison.json')['summaries'] if r['seed']==seed and r['arm']==arm and r['condition']=='add_contrast_BJJ')
                    if scopes!=previous['scopes'] or per_group!=previous['per_group']:
                        raise ValueError('Whole fixed-scope baseline scores differ')
                macro=[p['scores']['windows']['balanced_accuracy'] for p in per_group]
                summaries.append(dict(seed=seed,arm=arm,variant=variant,scopes=scopes,per_group=per_group,
                    group_macro_balanced_accuracy=float(np.mean([v for v in macro if v is not None]))))
                print(dict(seed=seed,arm=arm,variant=variant,
                    balanced=scopes['all_BJJ']['windows']['balanced_accuracy'],
                    specificity=scopes['all_BJJ']['windows']['specificity'],
                    recall=scopes['all_BJJ']['windows']['positive_recall']),flush=True)
    total=sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json'))
    if total!=3600:raise ValueError('Optimizer accounting differs')
    for p,h in plan['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Input changed during comparison')
    write(out/'comparison.json',dict(schema='heel-context-results-v44',protocol=PROTOCOL,summaries=summaries,
        optimizer_steps_total=total,trained_heads=36,reused_heads=18,crop_units=int(mask.sum()),BJJ_centers=216,
        independent_test=False,physical_identity_verified=False,clinical_results=None,promoted_model=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    result=read(out/'comparison.json');pose=read(out/'pose_receipt.json');features=read(out/'crop_feature_receipt.json')
    lines=['# 상호작용 문맥 영역 비교 v44','','전체 화면 / 영역 문맥 / 두 특징의 고정 평균을 같은 답지와 원본 그룹 제외 조건으로 비교했다. '
        'ACRN이나 GNN을 재현한 것이 아니라 관절 기반 영역 RGB 특징의 작은 비교실험이다.','',
        f"BJJ 중심 {pose['centers']}개 중 기하 후보 {pose['geometric_hypotheses']}개, 실제 다른 crop {pose['effective_crops']}개, "
        f"전체 화면 폴백 {pose['full_scene_fallbacks']}개다. 이 수치는 관절·접촉·소유자 정확도가 아니다.",
        f"새 crop {features['unique_crops']}개를 고정 인코더로 추론했다. 실제 인코더 입력은 재현 검사 포함 {features['actual_encoder_examples']}개다. 인코더 학습은 0회다.",
        '새 분류기 36개, 기존 분류기 재사용 18개, 실제 optimizer 업데이트 3,600회다.','',
        '## 같은 평가 범위의 비교','',
        '| 입력 | 특징 | 균형 정확도 | 비파지 특이도 | 파지 재현율 | 그룹 평균 균형 정확도 | 오탐 시간(초) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for variant in VARIANTS:
            rows=[r for r in result['summaries'] if r['arm']==arm and r['variant']==variant]
            means=[np.mean([r['scopes']['all_BJJ']['windows'][k] for r in rows]) for k in ('balanced_accuracy','specificity','positive_recall')]
            macro=np.mean([r['group_macro_balanced_accuracy'] for r in rows])
            fp=np.mean([r['scopes']['all_BJJ']['aggregate']['duration_counts']['fp_s'] for r in rows])
            lines.append(f'| {arm} | {variant} | '+' | '.join(f'{v:.4f}' for v in means)+f' | {macro:.4f} | {fp:.3f} |')
    lines+=['','## 범위별 균형 정확도','',
        '| 입력 | 특징 | 기존 | Strong 신규 | Cobrinha |','|---|---|---:|---:|---:|']
    for arm in ARMS:
        for variant in VARIANTS:
            rows=[r for r in result['summaries'] if r['arm']==arm and r['variant']==variant]
            values=[np.mean([r['scopes'][s]['windows']['balanced_accuracy'] for r in rows]) for s in ('old_primary','new_Strong','Cobrinha')]
            lines.append(f'| {arm} | {variant} | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines+=['','## 해석 제한','',
        '- 영역은 창의 중심 프레임에서만 구하고 같은 1.28초 문맥에 고정했다. 이동하는 몸을 추적한 결과가 아니다.',
        '- 상대 팔-발 근접 및 상체 관절을 포함한 범위일 뿐 실제 그립, 선수 ID, 관절 소유자 또는 공격 역할은 인증하지 않는다.',
        '- 가림이나 두 사람 후보 부족으로 실패하면 기존 전체 화면 특징을 정확히 재사용했다. 실패 프레임을 평가에서 제외하지 않았다.',
        '- 두 특징의 결합은 학습된 관계나 그래프가 아닌 고정 평균이다. 입력 차원 512와 분류기 1,026 파라미터를 유지했다.',
        '- 검토자 1의 AI 보조 개발용 답지와 BJJ 원본 그룹 3개뿐이다. 통계적 우월성, 독립 검증, 부상 예방을 주장하지 않는다.',
        '- 다른 발 관절기, 탭·해제 사건, 관절각, 회전 토크, 실시간 경고 성능은 이번 비교의 평가 대상이 아니다.',
        '- 어떤 모델도 서비스에 승격하지 않았다. 이전 답지와 실패 결과를 보존했다.','',
        '## 참고 문헌','',
        '- [RTMO, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_RTMO_Towards_High-Performance_One-Stage_Real-Time_Multi-Person_Pose_Estimation_CVPR_2024_paper.html): 보존된 공식 RTMO-L 추론 모델 사용.',
        '- [Actor-centric Relation Network, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/Chen_Sun_Actor-centric_Relation_Network_ECCV_2018_paper.html): 사람과 문맥 관계를 고려하는 발상의 참고 자료. 해당 네트워크의 재현이나 논문 수치 비교는 아니다.','']
    p=out/'report.md';content='\n'.join(lines)
    if p.exists() and p.read_text(encoding='utf-8')!=content:raise ValueError('Frozen report differs')
    if not p.exists():p.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={p.name:sha(p) for p in (out/'comparison.json',out/'comparison_protocol.json',out/'comparison_plan.json',p)},
        annotation_writes=0,encoder_updates=0,optimizer_steps_total=3600,independent_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('prepare','run','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='report':report(a.output)
    else:{'prepare':prepare,'run':run}[a.action](a.root,a.output)
