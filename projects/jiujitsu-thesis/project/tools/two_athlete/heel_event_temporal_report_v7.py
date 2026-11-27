"""Report candidate fragmentation and procedural delay, not false-positive reduction."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_temporal_v7 import MODES


def report(phase):
    rows=read(phase/'summary.json');stress=read(phase/'procedural_stress.json')
    receipt=read(phase/'receipt.json');totals=[]
    for model in ('coarse_uniform','global_baseline'):
        for mode in MODES:
            subset=[r for r in rows if r['model']==model and r['mode']==mode]
            totals.append(dict(model=model,mode=mode,candidate_episodes=sum(r['candidate_episodes'] for r in subset),
                  state_toggles=sum(r['state_toggles'] for r in subset),
                  active_score_samples=sum(r['active_score_samples'] for r in subset),
                  delays_s=[v for r in subset for v in r['confirmation_delays_s']],
                  event_accuracy=None,false_positive_reduction=None))
    write(phase/'aggregate.json',totals)
    lines=['# 가시적 그립 점수의 시간적 후보 안정화 v7','',
        '## 구현','',
        '전문가 정답 없이 개발 가능한 점수 후처리 모듈을 추가했다. 기존 두 head의 원본 점수는 보존하고, 단순 임계값·시간 간격 기반 EMA·지속 확인+히스테리시스의 세 비교군을 결과 전 고정했다. threshold0.5, 해제0.35, 진입/해제 확인0.64초, EMA tau0.32초, 시각 공백0.65초 초과 시 초기화다. 최적·보정·임상 기준이 아니라 개발용 설정이다.',
        '', '입력은 이미 확보한 유튜브 단일 카메라 6개 클립/5개 출처 그룹의 112개 점수다. 새로운 영상이나 학습은 없다. 두 head에 각각 같은 점수 후처리 정책을 적용했고 보류 전문가 정답·검토 화면은 변경하지 않았다.',
        '', '## 후보 구간 분절 결과','',
        '| 모델 | 방법 | 후보 구간 수 | 관측 점수 간 상태 전환 | 활성 점수 표본 수 |',
        '|---|---|---:|---:|---:|']
    for r in totals:
        lines.append(f"| {r['model']} | {r['mode']} | {r['candidate_episodes']} | {r['state_toggles']} | {r['active_score_samples']} |")
    lines.extend(['','전환 수는 연속된 관측 점수에서 상태가 달라진 횟수이며 클립 처음/끝에 인위적인 전환을 추가하지 않는다. 표본·출처는 이미 개발에 사용됐고, 겹치는 창은 독립 사건이 아니다.',
        '', '**후보 구간이 줄어든 것은 오탐 감소나 실제 그립 탐지 향상을 뜻하지 않는다.** 실제 사건을 놓치거나 짧은 사건 둘을 하나로 합칠 수도 있다. 힐 그립이 아닌 발 제어에 높은 점수를 주는 의미적 혼동은 후처리로 고쳐지지 않는다.',
        '', '## 시간과 지연','',
        '점수는 원래1.28초 RGB 창 전체를 사용한다. 원래 label/score 중심 시각을 알림 시각처럼 쓰지 않고, 보수적인 창 종료 시각 이후에만 후보 상태를 내보낸다. 이는 영상 시각 기준의 입력 인과성이지 실제 카메라 스트리밍·decode·GPU·네트워크 처리 지연을 측정한 결과가 아니다.',
        '', '지속 확인은 첫 높은 점수를 본 뒤 최소0.64초의 연속 관측을 요구한다. 사건 구간 시작은 확인된 현재 시각이며 과거 첫 높은 점수 시각으로 되돌리지 않는다. first_support와 confirmation_delay는 따로 기록했다. 높은 점수가 처음부터 있으면 실제 시작이 클립 전에 있었을 수 있으므로 left-censored로 표시한다. 끝까지 유지·데이터 누락·긴 시각 공백에서는 실제 종료를 알 수 없어 right-censored로 남긴다.',
        '', '이 지연은 실제 Heel Hook 시작이나 부상 발생에 대한 경고 지연이 아니다. 짧은 점수 구간을 삭제하는 것과 빠른 탐지 사이의 비용을 보고한 것이며, 부상 전에 충분히 경고할 수 있다는 주장에 사용하지 않는다.',
        '', '## 절차적 스트레스 검사','',
        '아래 입력은 인공 점수 시퀀스이며 주짓수 사건의 정답이나 전문가 답안이 아니다. 일부러 짧은 신호가 억제되는 비용도 포함했다.',
        '', '| 인공 점수 입력 | raw 후보 | EMA 후보 | 지속 확인 후보 |',
        '|---|---:|---:|---:|'])
    for name,item in stress.items():
        counts=[item['modes'][m]['candidate_episodes'] for m in MODES]
        lines.append(f'| {name} | {counts[0]} | {counts[1]} | {counts[2]} |')
    lines.extend(['',f"모든 입력 prefix에서 상태 저장·JSON 복원 후 결과가 같음을 {receipt['every_prefix_restart_exact']}개 조건으로 확인했다. 모델에 사용된 마지막 원본 프레임이 표시 가능 시각보다 미래가 아닌지도 {receipt['native_latest_input_before_available_checks']}회(112창x2head) 확인했다. 모델 자체가 관절 가림·컷·누락을 인식한다는 의미는 아니다. 실제 점수에는 자동 가림 판단이 없고, 명시적인 missing/시각 공백 입력 시 상태를 초기화한다.",
        '', '## 논문 연결','',
        '[Abu Farha·Gall, MS-TCN, CVPR2019](https://arxiv.org/abs/1903.01945)는 시간적 동작 분할의 과분절 문제와 smoothing loss를 다룬다. 이번 모듈은 그 문제의식을 참고한 인과적 후처리 기준선으로, MS-TCN 네트워크·학습 손실·논문 성능을 재현한 것은 아니다. 단순 EMA·지속 확인 자체를 새로운 학습 알고리즘으로 주장하지 않는다.',
        '', '논문에서 현재 보고할 수 있는 것은 후보 분절·지연·미래 입력 부재·재개 재현성이다. 실제 사건 정답을 확보하면 사건별 precision/recall과 onset 지연을 함께 평가해 안정화에 따른 미탐 비용을 확인해야 한다.',
        '', '## 원래 연구 목적과 한계','',
        '출력은 scene-level 후보이며 선수 ID나 공격받는 다리·무릎·발목에 연결되지 않았다. 해당 기술과 관절 운동학 분석을 연결하려면 선수별 관절 추적과 손−뒤꿈치 접촉의 별도 검증이 필요하다. 가시적 그립·탭·과신전·임상 위험은 이 후처리 결과로 확정할 수 없다.',
        '', '새 encoder inference0, optimizer 업데이트0, 실제 전문가 답안 생성0, 운영 경고0. 후보는 자동 학습 정답이나 독립 평가 정답으로 사용하지 않는다. 기존 v4 검토 페이지·모델·점수는 그대로다.'])
    path=phase/'report.md';content='\n'.join(lines)+'\n'
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Frozen report changed')
    if not path.exists():path.write_text(content,encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
    colors=['#526878','#168260','#aa4471'];x=np.arange(2)
    for i,mode in enumerate(MODES):
        selected=[next(r for r in totals if r['model']==model and r['mode']==mode) for model in ('coarse_uniform','global_baseline')]
        for axis,field in ((axes[0],'candidate_episodes'),(axes[1],'state_toggles')):
            axis.bar(x+(i-1)*.23,[r[field] for r in selected],width=.22,color=colors[i],label=mode.replace('_',' '))
    for axis in axes:
        axis.set_xticks(x,['Coarse uniform','Global baseline']);axis.set_ylim(bottom=0)
        axis.spines[['top','right']].set_visible(False);axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axes[0].set_ylabel('Unvalidated candidate segments');axes[1].set_ylabel('State changes between score samples')
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('6 development clips. Less fragmentation is not fewer false positives.',fontsize=11)
    if not (phase/'fragmentation.png').exists():fig.savefig(phase/'fragmentation.png',dpi=160)
    plt.close(fig)
    write(phase/'report_receipt.json',dict(files={n:sha(phase/n) for n in ('aggregate.json','report.md','fragmentation.png')},
          code_sha256=sha(Path(__file__)),event_accuracy=None,false_positive_reduction=None))
    print('Temporal candidate report ready; fragmentation/delay only; clinical alerts0')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True);report(parser.parse_args().phase)
