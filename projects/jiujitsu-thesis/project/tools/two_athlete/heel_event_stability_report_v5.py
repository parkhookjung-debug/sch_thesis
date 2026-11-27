"""Report score stability; flip pairing is an unvalidated inference candidate."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_event_stability_v5 import VARIANTS, statistics


def mirror_pair(original, mirrored):
    statistics(original,mirrored)
    return ((np.asarray(original)+np.asarray(mirrored))*.5).tolist()


def report(phase):
    plan = read(phase/'plan.json')
    summary = read(phase/'summary.json')
    scores = read(phase/'scores.json')
    rows = []
    pairs = {}
    for arm, values in scores.items():
        pair = mirror_pair(values['original'],values['mirror'])
        pairs[arm] = dict(window_keys=[w['key'] for w in plan['windows']],scores=pair,
                         status='new_unvalidated_inference_candidate_not_reference_or_production',
                         available_windows=24,full_clip_aggregation=None,accuracy=None,
                         new_optimizer_steps=0,calibrated=False,production_alerts=0,
                         mean_abs_change_from_original=float(np.mean(np.abs(np.asarray(pair)-values['original']))),
                         symmetry_by_construction_not_evidence_of_correctness=True)
        for variant in VARIANTS:
            original, changed = np.asarray(values['original']),np.asarray(values[variant])
            groups = defaultdict(list)
            for window, delta in zip(plan['windows'],np.abs(changed-original)):
                groups[window['source_group']].append(float(delta))
            rows.append(dict(model=arm,variant=variant,
                             **summary['models'][arm][variant],
                             group_balanced_mean_absolute_score_change=float(np.mean([np.mean(v) for v in groups.values()])),
                             source_group_mean_changes={k:float(np.mean(v)) for k,v in groups.items()}))
    write(phase/'group_diagnostics.json',rows)
    write(phase/'mirror_pair_candidate.json',pairs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    colors = {'global_baseline':'#506978','coarse_uniform':'#168260'}
    labels = {'global_baseline':'Global baseline','coarse_uniform':'Coarse uniform candidate'}
    x = np.arange(3)
    for arm,offset in (('global_baseline',-.18),('coarse_uniform',.18)):
        values = summary['models'][arm]
        axes[0].bar(x+offset,[values[v]['mean_absolute_score_change'] for v in VARIANTS],width=.34,color=colors[arm],label=labels[arm])
        axes[1].bar(x+offset,[values[v]['threshold_crossings'] for v in VARIANTS],width=.34,color=colors[arm])
    for axis in axes:
        axis.set_xticks(x,['Horizontal flip','Brightness x0.75','JPEG quality 35'])
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',alpha=.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel('Mean absolute score change')
    axes[0].legend(frameon=False,fontsize=9)
    axes[1].set_ylabel('Crossings of uncalibrated score 0.5')
    axes[1].set_yticks(range(0,8))
    figure.suptitle('24 development windows, 5 source groups. Stability, not event accuracy.',fontsize=12)
    path = phase/'stability.png'
    if not path.exists():
        figure.savefig(path,dpi=160)
    plt.close(figure)
    feature_receipt = read(phase/'feature_receipt.json')
    lines = ['# 힐 그립 모델 방향·화질 민감도 진단 v5','',
             '전문가 답안을 대신 만들지 않고, 동결한 두 후보의 입력 변화 민감도를 비교했다. 기존 6개 사례에서 결과 전 균등 선택한 24개 창, 5개 출처 그룹을 사용했다. 서로 겹치는 창과 같은 시합 사례는 독립 표본이 아니다.','',
             '| 모델 | 변화 | 평균 절대 점수 변화 | 최대 변화 | 0.5 기준 넘나듦 |',
             '|---|---|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['model']} | {row['variant']} | {row['mean_absolute_score_change']:.4f} | {row['max_absolute_score_change']:.4f} | {row['threshold_crossings']}/24 |")
    lines.extend(['','## 해석','',
        '이 고정 표본에서는 두 모델 모두 좌우 반전에 가장 민감했다. coarse uniform 후보의 점수 변화와 기준 교차 수는 기존 global보다 작았지만, 실제 사건의 정답이 없으므로 성능 향상이나 부상 예방 효과를 뜻하지 않는다. 압축·어두워짐은 그립을 보이지 않게 만들 수도 있어, 라벨 불변성이 보장된다는 주장도 하지 않는다.',
        '', '## 추가한 후보','',
        'mirror_pair_candidate.json에 원본·반전 점수 평균을 별도 후보로 저장했다. 입력과 그 반전의 두 점수를 평균하는 규칙은 쌍의 방향에 대해 대칭이지만, 틀린 점수 둘을 평균해도 틀릴 수 있다. 24개 선택 창만 적용했고 전체 영상 결과나 검토 화면의 두 고정 후보 점수를 대체하지 않았다. 자동 학습 라벨·운영 모델·확정 힐 그립 판정으로 사용하지 않는다.',
        '', '## 실행과 보호','',
        f"변환된 72개 창x7 views와 원본 재현 7회로 실제 {feature_receipt['original_encoder_examples']} encoder examples를 계산했다. 원본 특징 재현 최대 차이는 {feature_receipt['identity_max_absolute_error']}. encoder 학습과 head 업데이트는 0회이며 경고도 0건이다. 완료 캐시를 재사용할 수 있다. 원본과 검토 답안·두 고정 모델은 보존했다.",
        '', 'investigation_queue.json은 사례당 가장 불안정하거나 두 모델 점수 차이가 큰 창 1개를 우선 조사하도록 정렬한 내부 개발 목록이다. 6개 항목에 정답은 없고, 정확한 경우·부상 위험·믿을 수 있는 자동 답지라는 뜻이 아니다. 화면에 예측을 공개하여 진행 중인 전문가 검토에 영향을 주지 않는다.',
        '', '## 연구 근거와 한계','',
        '[Hendrycks·Dietterich, ICLR 2019](https://arxiv.org/abs/1903.12261)의 일반 화질 변화에 대한 강건성 평가 원칙을 참고했다. ImageNet-C 전체 시험이나 논문 성능을 재현한 것은 아니다.',
        '[Lakshminarayanan 등, NeurIPS 2017](https://arxiv.org/abs/1612.01474)의 불확실성 연구를 참고했으나, 같은 backbone을 공유하는 현재 두 head의 불일치를 보정된 확률·독립 deep ensemble 불확실성으로 취급하지 않는다.',
        '', '이번 결과는 기존 개발 자료의 입력 민감도 진단이다. 새 출처 일반화·추적 정확도·heel-grip 사건 정확도·탭 탐지·시간 경계·임상 위험은 검증하지 않았다.',
        '', '## 다음 단계','',
        '전문가 최소 사건 결과를 확보하고 별도 출처의 평가 기준을 고정한 뒤, 좌우 반전 증강 및 원본·반전 일관성 학습을 기존 동일 용량·동일 단계 수 모델과 비교한다. 학습용 증강과 평가용 화질 변형을 분리하고, 기준 모델뿐 아니라 반전 평균 추론 후보도 함께 대조한다. 정답 없는 안정성만으로 가장 좋은 모델을 선택하지 않는다.'])
    text = '\n'.join(lines)+'\n'
    doc = phase/'report.md'
    if doc.exists() and doc.read_text(encoding='utf-8')!=text:
        raise ValueError('Frozen report changed')
    if not doc.exists():
        doc.write_text(text,encoding='utf-8')
    write(phase/'report_receipt.json',dict(files={n:sha(phase/n) for n in ('group_diagnostics.json','mirror_pair_candidate.json','stability.png','report.md')},
          code_sha256=sha(Path(__file__)),expert_accuracy=None,training_steps=0,production_alerts=0))
    print('Stability report and separate mirror-pair candidate ready; no accuracy/GT/alert claims')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,required=True)
    report(parser.parse_args().phase)
