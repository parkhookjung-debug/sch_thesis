"""Count raw IDs, text-screened candidates, metadata and verified files separately."""
from pathlib import Path
from collections import Counter
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_youtube_bulk_v73 import clean,check


def summarize(base):
    check(base); raw=read(base/'inventory.json'); gated=read(base/'gated/inventory.json')
    health=read(base/'health/receipt.json'); metadata={}; errors=set()
    for folder in (base/'metadata',base/'gated/metadata'):
        for p in folder.glob('*.json'):
            if p.name.endswith('_error.json'):errors.add(p.name.removesuffix('_error.json'))
            else:metadata[p.stem]=read(p)
    copies=[r for r in gated['candidates'] if r['local_source']]
    if len(copies)!=health['source_files_decoded']:raise ValueError('Every acquired source needs decode check')
    triage=read(base/'sample_triage.json'); screened={r['video_id']:r for r in triage['sources']}
    if set(screened)!={r['id'] for r in copies}:raise ValueError('Sample triage must match acquired files')
    triage_counts=dict(Counter(r['category'] for r in screened.values()))
    retry=read(base/'gated/size_retry_receipt.json')
    raw_counts={k:raw['summary'][k] for k in ('search_queries','search_successes','raw_search_hits',
        'unique_video_ids','previously_known_ids','new_video_ids')}
    summary=dict(raw_counts,related_new_candidates=len(gated['candidates']),
        new_related_publishers=len({r['channel_id'] for r in gated['candidates'] if r.get('channel_id')}),
        metadata_request_slots=len(read(base/'discovery.json')['metadata_selection'])+len(read(base/'gated/discovery.json')['metadata_selection']),
        all_fresh_metadata_verified=len(metadata),metadata_attempt_failures=len(errors-set(metadata)),
        CC_signaled_metadata_videos=sum(bool(r.get('cc_signal')) for r in metadata.values()),
        acquired_source_files=len(copies),acquired_source_bytes=sum(Path(r['local_source']).stat().st_size for r in copies),
        acquired_publishers=len({r['channel_id'] for r in copies}),
        acquired_duration_s=health['total_duration_s'],decoded_sample_frames=health['decoded_samples'],
        source_groups_independently_verified=0,whole_clip_scene_eligibility_verified=0,
        joint_annotations=0,model_training_steps=0)
    distribution={c:sum(c in r['query_strata'] for r in gated['candidates']) for c in
                  ('heel_match','heel_technique','entanglement','sparring','other_lock','control')}
    write(base/'collection_summary.json',dict(summary=summary,overlapping_search_strata_counts=distribution,
        sources=[dict(video_id=r['id'],title=r.get('title'),channel=r.get('channel'),local_source=r['local_source'],
                 source_sha256=r['source_sha256'],source_url='https://www.youtube.com/watch?v='+r['id']) for r in copies],
        sample_triage_counts=triage_counts,
        inventories={n:sha(base/n) for n in ('inventory.json','gated/inventory.json','health/receipt.json',
                                          'sample_triage.json','gated/size_retry_receipt.json')},
        eligibility_pending=True,splits_assigned=False,prior_research_unchanged=True))
    lines=['# v73: 신규 유튜브 영상 대량 수집 결과','',
        '유지하는 주제: 단일 카메라 주짓수 힐훅 영상에서 가림 수준에 따른 RTMW 기반 하체 관절 추정의 정확도와 분석 가능성 평가.','',
        '## 실제 수집량','']+[f'- {k}: {v}' for k,v in summary.items()]
    lines+=['','## 수치를 읽는 방법','',
        '새 ID는 기존 프로젝트 목록에 없다는 뜻이다. 새로운 경기·선수·촬영 세션이라는 인증은 아니다.',
        '관련 후보는 제목·설명 기준 선별 결과이며 실제 힐훅 존재·가림·단일 카메라·두 선수 여부를 검증한 수가 아니다.',
        '검토 대상은 전체 동영상이 아니라 컷/리플레이 없는 단일 카메라 연속 구간으로 정해야 한다.',
        '경기 영상에는 심판과 배경 인물이 있을 수 있다. 순수 2인 주 분석은 적합한 구간을 골라야 한다.',
        'CC 표시가 있는 관련 신규 영상만 파일로 확보했다. 일반/미확인 라이선스도 링크 후보로 보존했다.',
        '원 게시자의 실제 권리와 공개 재배포·출처 표기는 별도 확인 사항이다. 접근 제한을 우회하지 않았다.',
        '파일당 세 시점의 디코딩 확인은 파일 정상 여부와 예비 선별용이다. 전체 영상의 적합성이나 동작 정답이 아니다.',
        '새 관절 답지, 새 모델 학습, 정확도 상승과 부상 예방 효과는 이번 수집 단계에서 평가하지 않았다.','',
        '## 샘플 화면의 예비 선별','',
        '45개 샘플 화면을 AI 보조자가 직접 확인했다. 전문가 정답이나 전체 구간 판정은 아니다.',
        '하체 제어 후보 4개, 비교용 가드/패스 후보 3개, 배경 인물 포함 보조 후보 3개,',
        '편집 구간 별도 검토 2개, 주 분석 제외 후보 3개로 나눴다.',
        '**15개 파일 확보를 15개 힐훅 원본 확보로 해석하면 안 된다.** 힐훅 확정 구간은 아직 0개다.',
        '파일의 영상 ID가 새로워도 같은 원본의 재업로드일 수 있다. 원 촬영 세션 대조가 필요하다.','',
        '## 검색 범주별 관련 후보','',
        '한 영상이 여러 검색 범주에 들어갈 수 있으므로 아래 수를 더해 전체 영상 수로 쓰면 안 된다.','']
    lines += [f'- {c}: {n}' for c,n in distribution.items()]
    lines += ['','## 실제 확보 파일의 유튜브 출처','']
    for r in copies:
        t=screened[r['id']]
        lines.append(f"- [{clean(r['title'])}](https://www.youtube.com/watch?v={r['id']}) | {clean(r['channel'])} | {r.get('duration')}초 | {t['category']} | {t['observation']}")
    lines += ['','## 다음 선별 순서','',
        '1. 심판 없는 시범/스파링 구간을 우선 검토하고, 경기의 심판·배경 인물 구간을 분리한다.',
        '2. 힐훅/일반 얽힘/다른 하체 관절기/비관절기 비교 구간을 사람이 확인한다.',
        '3. 같은 경기·촬영·선수·체육관·재업로드를 묶고 독립 시험 그룹을 먼저 남긴다.',
        '4. 구간별 가림과 선수별 관절 정답을 만들고 RTMW 원본 출력의 위치/소유권을 평가한다.','',
        '[YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en)','']
    target=base/'collection_report.md'; content=('\n'.join(lines)).encode('utf-8')
    if target.exists() and target.read_bytes()!=content:raise ValueError('Collection report sealed')
    if not target.exists():target.write_bytes(content)
    print(summary,flush=True)


if __name__=='__main__':summarize(Path('output/heel_youtube_bulk_v73'))
