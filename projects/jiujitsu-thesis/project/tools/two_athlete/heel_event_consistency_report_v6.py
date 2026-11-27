"""Report prespecified weak-held criteria and unlabelled transfer stability honestly."""
import argparse
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_consistency_v6 import ARMS,success
from heel_event_consistency_data_v6 import STABILITY


def report(phase):
    models=read(phase/'training/summary.json')['models']
    seal=read(phase/'protocol_seal.json')
    if seal['v6_heads_existed_at_seal'] or seal['document_sha256']!=sha(phase/'protocol.md') or seal['input_plan_sha256']!=sha(phase/'inputs/plan.json'):
        raise ValueError('Written protocol changed or not sealed before fitting')
    output=phase/'report';output.mkdir(exist_ok=True)
    rows=[];decisions=[]
    for fold in sorted({r['fold'] for r in models if r['held_group'] is not None}):
        by_arm={}
        for arm in ARMS:
            selected=[r for r in models if r['fold']==fold and r['arm']==arm]
            if len(selected)!=3 or len({r['seed'] for r in selected})!=3:raise ValueError('Three fixed seeds required')
            gaps=np.array([r['held_mean_absolute_flip_gap'] for r in selected])
            bce=np.array([r['held_original']['weak_label_BCE'] for r in selected])
            separation=np.array([r['held_original']['weak_positive_mean']-r['held_original']['weak_negative_mean'] for r in selected])
            result=dict(fold=fold,arm=arm,gap=float(gaps.mean()),gap_seed_sd=float(gaps.std(ddof=1)),
                        bce=float(bce.mean()),bce_seed_sd=float(bce.std(ddof=1)),separation=float(separation.mean()),
                        mirror_pair_weak_bce=float(np.mean([r['held_pair']['weak_label_BCE'] for r in selected])),
                        observed_weak_windows=selected[0]['held_original']['observed_weak_windows'],
                        seed_records=[dict(seed=r['seed'],gap=r['held_mean_absolute_flip_gap'],
                             weak_bce=r['held_original']['weak_label_BCE']) for r in selected],independent_accuracy=None)
            by_arm[arm]=result;rows.append(result)
        for arm in ARMS[1:]:
            decisions.append(dict(fold=fold,arm=arm,**success(by_arm['original_only'],by_arm[arm])))
    overall={arm:all(r['passed'] for r in decisions if r['arm']==arm) for arm in ARMS[1:]}
    write(output/'held_source_results.json',dict(rows=rows,decisions=decisions,overall_development_criteria_pass=overall,
          independent_accuracy=None,source_groups=2,seed_sd_is_not_generalization_uncertainty=True,
          protocol_sha256=sha(phase/'protocol.md'),hyperparameter_search=False))
    lines=['# 반전 증강·일관성 학습: 출처 분리 개발 실험 v6','',
        '## 연구 질문과 설계','',
        '단일 카메라 영상의 가시적 힐 그립 후보에서 방향 민감도가 줄어드는지 검증했다. 기존 방식·반전 증강·반전 증강+일관성 MSE를 같은 22,884개 파라미터와 60회 업데이트로 비교했고, 초기값 721·722·723을 사용했다. 계수·통과 기준·자료 분리는 결과 전 로컬 계획에 고정했다. 공개 사전등록이나 논문 전체 재현은 아니다.',
        '', '기존 AI 약한 양성36·음성54, 총90개 창을 사용했다. unknown214·미라벨 probe·시합 자료는 optimizer에서 제외했다. 반복 영상은 같은 출처 그룹으로 묶었다. 실제 지도 학습 출처는 두 그룹뿐이며 모두 기존 개발 사용 자료여서 독립 일반화 시험은 아니다.',
        '', '## 출처 분리 결과','',
        '각 수치는 초기값3개 평균이다. BCE는 AI 추정 라벨과의 일치도이지 전문가 사건 정답의 정확도가 아니다. Gap은 원본·반전 점수의 평균 절대 차이다.',
        '', '| 보류 출처 | 비교군 | Gap | 약한 BCE | 약한 양성−음성 평균 차이 | 반전 평균 추론 BCE |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:
        source='BattleBeetle' if 'battle' in r['fold'] else 'Strong For Life'
        lines.append(f"| {source} | {r['arm']} | {r['gap']:.5f} | {r['bce']:.5f} | {r['separation']:.5f} | {r['mirror_pair_weak_bce']:.5f} |")
    lines.extend(['','## 고정 기준 판정','',
        '각 보류 출처에서 기존 대비 Gap20% 이상 감소, 원본 약한 BCE 증가0.02 이하, 약한 양성−음성 점수 차이0.02 이상을 모두 요구했다. 두 출처 모두 통과해야 제한적인 개발 지지로 분류한다. 이 기준은 영상 사건 정확도나 임상 기준이 아니다.',''])
    for r in decisions:
        lines.append(f"- {r['fold']}/{r['arm']}: {'통과' if r['passed'] else '미통과'}, Gap 상대 감소 {r['relative_gap_reduction']*100:.1f}%, BCE 변화 {r['weak_bce_increase']:+.5f}.")
    lines.extend(['',f"두 출처 동시 기준: 반전 증강 {'통과' if overall['flip_augmentation'] else '미통과'}, 일관성 추가 {'통과' if overall['flip_consistency'] else '미통과'}.",
        '', '통과 여부와 무관하게 안정성만으로 사건 인식 향상이나 최고의 모델을 확정하지 않는다. 양성·음성 분리가 약하거나 일부 출처 BCE가 악화되면 상충 결과로 보고한다. 계수나 임계값을 이 결과에 맞춰 다시 바꾸지 않았다.',
        '', '## 논문 근거','',
        '[Laine·Aila, ICLR2017](https://arxiv.org/abs/1610.02242)의 Π-model 예측 일관성 원리를 동결 RGB 특징의 weak visible-grip head에 제한해 적용했다. 원본·반전 MSE, 계수0.5의 15회 선형 warmup을 사용했다. 원 논문의 무작위 증강·dropout·temporal ensemble·미라벨 학습과는 다르며 그 성능 수치를 차용하지 않는다.',
        '[Mean Teacher, NeurIPS2017](https://arxiv.org/abs/1703.01780)는 교사 가중치 평균 방식으로 이번 구현과 구별한다.',
        '', '## 재현과 학습 비용','',
        '27개 모델 x60회=본 학습1,620회 업데이트다. 반전 특징90창x7views+원본 재현7회=637 encoder examples이며 encoder 자체는 학습하지 않았다. 입력 파이프라인 원본 특징 재현 차이0. 같은 초기값에서는 비교군 초기 가중치가 같다. 반전 비교군은 모델당 두 view를 사용하므로 같은 파라미터·업데이트 수가 같은 연산 비용을 뜻하지 않는다.',
        '', 'Windows 진행 기록 교체 오류1회는 이미 저장된 step60 checkpoint와 임시 기록을 검증해 복구했다. step45 이전 기록도 보존했으며 새 optimizer 업데이트 없이 복구했다. 재개 검증의 추가 업데이트는 별도 검증 영수증에 기록한다.',
        '', '초기값별 수치와 표본 수를 JSON에 보관했다. 세 초기값의 표준편차는 학습 변동이지 선수·경기 일반화 신뢰구간이 아니며 유의확률을 계산하지 않는다.',
        '', '## 원래 연구 목적과 관계','',
        '이번 모듈은 힐 그립 후보를 안정적으로 구분하는 사건 인식 부분이다. 선수 ID·무릎/발목 좌표 추적, 손−뒤꿈치 접촉 위치, 숨겨진 관절 회전이나 부하를 복원한 결과는 아니다. 따라서 부상 위험 분석에 앞서 필요한 영상 사건 인식의 한 요소로만 연결한다.',
        '', '전문가 사건 검토는 기존 v4 화면과 두 고정 후보로 계속 진행할 수 있으며, 이번 새 모델이 그 답안·화면·점수를 대체하지 않았다. 탭·과신전·사건 시작/종료·실시간 경고·인대 손상·부상 예방 효과는 검증하지 않았고 운영 경고는0건이다.',
        '', '## 다음 근거 확보','',
        '두 전문가 사건 결과를 검증하고, 가능하면 선수·세션·영상 출처가 분리된 새 자료에 정답 기준을 고정한 뒤 오탐/미탐·사건별 성능을 비교해야 한다. 현재 결과를 독립 정확도로 발표해서는 안 된다.'])
    path=output/'results.md';text='\n'.join(lines)+'\n'
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Frozen report differs')
    if not path.exists():path.write_text(text,encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    folds=sorted({r['fold'] for r in rows});x=np.arange(2)
    colors=['#506978','#168260','#ac4670']
    for i,arm in enumerate(ARMS):
        selected=[next(r for r in rows if r['fold']==fold and r['arm']==arm) for fold in folds]
        for axis,metric,sd in ((axes[0],'gap','gap_seed_sd'),(axes[1],'bce','bce_seed_sd')):
            axis.bar(x+(i-1)*.23,[r[metric] for r in selected],width=.22,color=colors[i],
                     yerr=[r[sd] for r in selected],capsize=3,label=arm.replace('_',' '))
    for axis in axes:
        axis.set_xticks(x,['BattleBeetle held','Strong For Life held'])
        axis.spines[['top','right']].set_visible(False);axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axes[0].set_ylabel('Mean absolute original/flip score gap')
    axes[1].set_ylabel('BCE against AI weak labels (not accuracy)')
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Source-held development diagnostics. Bars: 3-seed mean; error bars: seed SD.',fontsize=11)
    if not (output/'held_source.png').exists():fig.savefig(output/'held_source.png',dpi=160)
    plt.close(fig)
    write(output/'receipt.json',dict(files={n:sha(output/n) for n in ('held_source_results.json','results.md','held_source.png')},
          code_sha256=sha(Path(__file__)),independent_accuracy=None,production_alerts=0))
    print(dict(development_criteria=overall,independent_accuracy=None,production_alerts=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);report(parser.parse_args().phase)
