"""Post-run constant-output audit; does not tune or replace sealed experiments."""
import argparse
from pathlib import Path

import numpy as np

from heel_binary_core_v36 import metrics
from heel_setup_geometry_probe_v1 import read, sha, write


def diagnose(result):
    rows=[]
    for s in result['summaries']:
        window=s['primary']['windows']; c=np.asarray(window['confusion'],dtype=np.int64)
        if c.shape!=(2,2) or np.any(c<0) or c.sum()!=window['known_centers']:
            raise ValueError('Valid primary binary confusion required')
        negative,positive=map(int,c.sum(axis=1))
        y=np.array([0]*negative+[1]*positive,dtype=np.int64)
        always_positive=metrics(y,np.ones(len(y),dtype=np.int64))
        always_negative=metrics(y,np.zeros(len(y),dtype=np.int64))
        group_scores=[g['primary']['windows']['balanced_accuracy'] for g in s['per_group']]
        if not group_scores or any(v is None for v in group_scores):
            raise ValueError('Both reference classes required for each group diagnostic')
        rows.append(dict(seed=s['seed'],arm=s['arm'],condition=s['condition'],
            confusion=c.tolist(),pooled_balanced_accuracy=window['balanced_accuracy'],
            macro_source_group_balanced_accuracy=float(np.mean(group_scores)),
            specificity=window['specificity'],positive_recall=window['positive_recall'],
            all_predictions_positive=bool(c[:,0].sum()==0),
            identical_to_always_positive_baseline=window==always_positive,
            always_positive_baseline=always_positive,always_negative_baseline=always_negative,
            secondary_specificity=s['secondary_new_BJJ']['windows']['specificity']))
    combined=[r for r in rows if r['condition']=='add_new_BJJ_and_Sambo']
    if len(combined)!=6: raise ValueError('All paired arms and seeds required')
    return dict(schema='heel-ablation-failure-diagnostic-v40',rows=rows,
        all_combined_models_collapsed=all(r['identical_to_always_positive_baseline'] for r in combined),
        model_promotion_performed=False,clinical_warning_deployment=False,
        optimizer_steps=0,annotation_writes=0,independent_test=False,
        posthoc_diagnostic=True,no_test_threshold_tuning=True)


def report(audit):
    lines=['# 비교학습 판정 및 실패 분석 v40','','확인일: 2026-10-07.', '',
        '**결론: 새 답지를 실제 학습에 사용했지만 유용한 파지/비파지 구분 향상은 확인하지 못했다.**', '',
        '새 주짓수와 삼보를 추가한 6개 모델(입력 2종 × 시드 3개)은 기존 평가 72개 중심 프레임을 '
        '모두 파지로 판정했다. 균형 정확도 0.5는 항상 파지라고 출력하는 기준 모델과 완전히 같다. '
        '정확도 77.78%, 파지 재현율 100% 또는 구간 F1 0.5만 제시하면 실제 판별 능력을 과장한다. '
        '비파지 중심 프레임 16개를 전부 오탐했고 비파지 시간 약 6.093초 전체를 파지로 표시했다.', '',
        '| 입력 | 학습 자료 | 합산 균형 정확도 | 원본 그룹별 균형 정확도 평균 | 비파지 식별률 |',
        '|---|---|---:|---:|---:|']
    names={'old_only':'기존만','add_new_BJJ':'새 주짓수 추가','add_new_BJJ_and_Sambo':'새 주짓수 + 삼보 추가'}
    for arm in ('single_frame','temporal_mean'):
        for condition in names:
            rows=[r for r in audit['rows'] if r['arm']==arm and r['condition']==condition]
            lines.append(f"| {arm} | {names[condition]} | "+
                ' | '.join(f"{np.mean([r[k] for r in rows]):.4f}" for k in
                    ('pooled_balanced_accuracy','macro_source_group_balanced_accuracy','specificity'))+' |')
    lines += ['','## 왜 숫자만 보면 안 되는가','',
        '- 원본별 클래스 분포가 극단적으로 다르다. 기존 Penco 평가 창에는 파지 50개·비파지 1개, '
        'Strong에는 파지 6개·비파지 15개가 있다. 합산 점수 변화에는 이 구성의 영향이 크다.',
        '- 새 주짓수만 추가했을 때 합산 점수는 오르지만 비파지 식별률은 0으로 낮아졌고 '
        '원본 그룹별 균형 정확도 평균도 기존 0.5보다 낮아졌다.',
        '- 새 주짓수 보조 평가에서도 모든 조건이 전체 구간을 파지로 출력했다. '
        '구간 F1 1.0은 긴 파지 구간과 전체 영상 예측이 tIoU 0.5를 넘는 결과이지 정확한 경계 분리 성공이 아니다.',
        '- 비파지 식별률 0인 모델은 경고 도구로 승격하지 않았다. 기존 모델·답지·실패 결과는 그대로 보존했다.', '',
        '## 다음 연구 우선순위','',
        '1. 서로 다른 선수·체육관의 관측 가능한 비파지, 단순 발 잡기, 다른 발 관절기 구간을 확보한다. '
        '가림 구간은 음성으로 바꾸지 않는다.',
        '2. 학습·검증·평가를 원본 그룹 단위로 나누고 각 그룹에 파지와 비파지를 함께 포함한다. '
        '조정이 필요하면 학습·검증에서만 하고 고정 평가에는 맞추지 않는다.',
        '3. 전체 화면 특징과 두 선수의 팔-발 상호작용 영역 특징을 같은 답지·평가 범위에서 비교한다. '
        '새 모델을 추가하기 전에 상수 출력 기준과 비파지 식별률을 함께 보고한다.', '',
        '이번 진단은 학습 후 오류 해석이다. 추가 최적화·답지 수정·평가 임계값 조정은 없었다. '
        '독립 평가, 부상 예측 또는 부상 예방 효과의 입증이 아니다.', '']
    return '\n'.join(lines)


def run(out):
    result=read(out/'comparison.json'); receipt=read(out/'result_receipt.json')
    if any(sha(out/name)!=h for name,h in receipt['outputs'].items()):
        raise ValueError('Sealed result changed')
    audit=diagnose(result); write(out/'failure_diagnostic.json',audit)
    path=out/'failure_report.md'; content=report(audit)
    if path.exists() and path.read_text(encoding='utf-8')!=content:
        raise ValueError('Frozen diagnostic differs')
    if not path.exists(): path.write_text(content,encoding='utf-8')
    write(out/'failure_receipt.json',dict(code_sha256=sha(Path(__file__)),
        inputs={'comparison.json':sha(out/'comparison.json'),'result_receipt.json':sha(out/'result_receipt.json')},
        outputs={p.name:sha(p) for p in (out/'failure_diagnostic.json',path)},
        optimizer_steps=0,annotation_writes=0,model_promotion=False))
    print(dict(all_combined_models_collapsed=audit['all_combined_models_collapsed'],model_promotion=False,optimizer_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); run(a.output)
