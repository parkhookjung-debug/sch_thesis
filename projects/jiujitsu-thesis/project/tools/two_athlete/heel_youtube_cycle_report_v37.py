"""Report source discovery separately from actual repeated supervised training."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write


def build(stage,out):
    search=[read(stage/'output'/n/'inventory.json') for n in ('heel_youtube_search_v37','heel_youtube_search_extra_v37')]
    intake=[read(stage/'output'/n/'inventory.json') for n in ('heel_youtube_intake_v37','heel_youtube_intake_extra_v37')]
    rows=[r for p in search for r in p['candidates']];unique={r['id']:r for r in rows}
    sources=[r for p in intake for r in p['sources']]
    repeated=stage/'output/heel_balanced_repeat_v37';result=read(repeated/'comparison.json')
    decisions=[dict(video_id='DoPxa1Qp-tY',role='BJJ_development_review_candidate',
        source_group='strong_for_life_demo_OB5Z',group_reason='visually same instructor/athletes and gym as prior source; conservatively joined',
        continuous_candidate_ranges=[[5.5,15.5],[33.5,50.]],human_truth=False,
        scene_notes='two foreground athletes with bystanders; intro/outro and cuts excluded from candidate windows',
        state_status='not adjudicated',independent_test_candidate=False),
        dict(video_id='CdbxHeFYtJA',role='cross_sport_grappling_foot_control_auxiliary_candidate',
        source_group='battlebeetle_marina_sambo_pending_session_audit',
        group_reason='different visible athletes/gym; session identity provisional, not certified',
        continuous_candidate_ranges=[[8.5,19.5],[21.5,30.]],human_truth=False,
        scene_notes='Sambo-uniform demonstration; not silently counted as BJJ-only data; foreground pair and background trainees',
        state_status='not an automatic heel-hook negative from the title',independent_test_candidate=False),
        dict(video_id='UaSqlrmlr3I',role='reference_only_not_selected_for_state_training',
        group_reason='visual screen mostly standing explanation, close-up or bystanders; no sufficient full-body pair sequence selected',
        continuous_candidate_ranges=[],human_truth=False,independent_test_candidate=False)]
    out.mkdir(parents=True,exist_ok=True)
    write(out/'next_candidates.json',dict(schema='heel-next-candidates-v37',decisions=decisions,
        analyst='AI developer visual screening, not expert truth',new_supervised_labels=0,new_video_supervised_steps=0))
    summary=dict(schema='heel-youtube-cycle-v37',metadata_candidates=len(unique),cc_signaled_candidates=sum(r['cc_signal'] for r in unique.values()),
        downloaded_sources=len(sources),screened_sources=len(sources),new_video_supervised_training=False,
        repeat_optimizer_steps=result['optimizer_steps_total'],independent_test=False,clinical_results=None)
    write(out/'summary.json',summary)
    lines=['# 유튜브 신규 후보 검색 및 반복 학습 v37','','진행일: 2026-10-07.',
        '**새 영상 검색·입수와 기존 답지 반복 학습을 별도로 수행했다. 새 영상 답지를 자동 정답으로 만들지는 않았다.**','',
        f"- 공개 검색 6개에서 메타데이터 후보 {len(unique)}개를 확인했다. CC 신호가 있는 후보는 {summary['cc_signaled_candidates']}개다.",
        '- 검색 결과에는 등반 힐훅, 로봇 시연, 하체 기술과 무관한 영상도 있었다. 검색어·제목을 학습 라벨로 사용하지 않았다.',
        '- CC 신호를 재확인한 새 원본 3개를 입수해 네이티브 타임스탬프 장면표를 만들었다. 비공개 접근·쿠키·로그인·접근 우회는 없었다.', '',
        '## 새 원본의 역할','',
        '| 원본 | 출처 | 실제 장면 검토 후 역할 |', '|---|---|---|']
    for source in sources:
        d=next(d for d in decisions if d['video_id']==source['video_id'])
        label={'BJJ_development_review_candidate':'주짓수 개발용 추가 구간 후보; 기존 원본 그룹에 합침',
            'cross_sport_grappling_foot_control_auxiliary_candidate':'삼보/그래플링 발 제어 보조 후보; BJJ 시험으로 세지 않음',
            'reference_only_not_selected_for_state_training':'대부분 설명 장면이라 상태 학습 후보에서 제외'}[d['role']]
        lines.append(f"| [{source['video_id']}]({source['url']}) | {source['author']} | {label} |")
    lines+=['','각 영상의 제목·게시자·URL·저장된 CC 표시와 원본 해시는 입수 receipt에 남겼다. 권리 사슬을 법적으로 인증한 기록은 아니다.',
        '원본이나 모델을 재배포하지 않는 로컬 개발용 분석이며, 시합 영상의 기존 사용 제한은 변경하지 않았다.', '',
        '## 실제 반복 학습','',
        '- 기존 v36의 동일 프레임 특징·사람 답지·원본 분리·초기 가중치를 유지하고 학습 손실에 클래스 가중치를 추가했다.',
        '- 클래스 가중치는 학습 표본 수로만 N/(2·클래스 수)로 계산했다. 평가 답지를 가중치 계산에 쓰지 않았다.',
        f"- 실제 추가 업데이트 {result['optimizer_steps_total']}회: 두 방법 × 두 원본 분리 × seed 3개 × 100회.",
        '- v36 실패 결과를 본 뒤 설계한 탐색적 후속 실험이다. 새 독립 시험 결과가 아니다.',
        '- 위 새 영상 3개는 아직 감독학습에 들어가지 않았다. 후보 검색·입수를 새 영상 학습 완료로 표현하지 않는다.', '',
        '| seed | 방법 | 균형 정확도 | 사건 F1 | 기존 사건 F1 |', '|---|---|---:|---:|---:|']
    for r in result['summaries']:
        lines.append(f"| {r['seed']} | {r['arm']} | {r['windows']['balanced_accuracy']:.4f} | {r['aggregate']['event_f1']:.4f} | {r['frozen_unweighted_aggregate']['event_f1']:.4f} |")
    lines+=['','이번 반복에서는 클래스 가중치만으로 개선이 나타나지 않았다. 반복 횟수만 더 늘려 성공을 주장하지 않고 결과를 보존한다.', '',
        '## 다음 입력 준비','',
        '- DoPxa1Qp-tY의 5.5–15.5초, 33.5–50초와 CdbxHeFYtJA의 8.5–19.5초, 21.5–30초를 연속 검토 후보로 기록했다.',
        '- 이 범위는 모델 점수가 아닌 원본 장면표를 보고 선택했다. 촬영이 편집된 경우 상태 경계와 관측 불가를 추가 검토한다.',
        '- 영상 내 파지 전·중·후를 확인하고, 다른 발 제어를 따로 구분해야 새 감독학습 자료로 반영할 수 있다.',
        '- AI 표시를 수정하는 최소 검토 방식으로 확장하되, 자동 후보는 별도로 저장하고 사람이 확인하기 전에는 사람 정답이나 독립 평가로 취급하지 않는다.', '',
        '## 해석 한계','',
        '이번 작업은 새로운 관절 추적 정확도, 실제 부상 위험, 예방 효과를 입증하지 않는다. '
        '새로운 영상 파일과 새로운 독립 원본 그룹은 같지 않으며, 동일 세션/선수가 섞이면 그룹을 함께 유지해야 한다. '
        '단일 검토자 답지의 품질과 충분한 상태 다양성이 확보돼야 후속 결과를 해석할 수 있다.', '']
    text='\n'.join(lines);path=out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Frozen cycle report differs')
    if not path.exists():path.write_text(text,encoding='utf-8')
    write(out/'receipt.json',dict(report_sha256=sha(path),summary_sha256=sha(out/'summary.json'),
        candidates_sha256=sha(out/'next_candidates.json'),code_sha256=sha(Path(__file__)),
        repeat_comparison_sha256=sha(repeated/'comparison.json'),new_video_supervised_steps=0))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    build(Path(__file__).resolve().parent,a.output)
