"""Union by YouTube ID, not by search hit or channel; provenance retained."""
import argparse
from pathlib import Path
from heel_source_search_v49 import verify, FIELDS
from heel_setup_geometry_probe_v1 import read, sha, write


def merge_candidate(rows, entry, batch):
    ident = entry['id']
    if ident not in rows:
        rows[ident] = dict(entry, discovery_batches=[], metadata_verified=False,
            cc_signal=False, source_files=[], source_status='link_candidate_metadata_pending')
    row = rows[ident]
    if row['previously_discovered'] != entry['previously_discovered'] or row['prior_local_file'] != entry['prior_local_file']:
        raise ValueError('Prior inventory identity mismatch')
    if batch not in row['discovery_batches']: row['discovery_batches'].append(batch)
    row['query_strata'] = sorted(set(row['query_strata']) | set(entry['query_strata']))
    row['queries'] = sorted(set(row['queries']) | set(entry['queries']))
    return row


def catalog(base):
    rows = {}; successes = 0; queries = 0; errors = []; download_errors = []; meta_ids = set()
    for batch in ('finalized', 'cc_filtered', 'gated_acquisition'):
        folder = base/batch; plan = verify(folder); discovery = read(folder/'discovery.json')
        successes += discovery['query_successes']; queries += len(plan['queries'])
        download_errors.extend(dict(batch=batch, **read(p)) for p in (folder/'sources').glob('*/error.json'))
        for e in discovery['candidates']:
            row = merge_candidate(rows, e, batch); ident = e['id']; p = folder/'metadata'/(ident+'.json')
            if p.exists():
                meta = read(p); meta_ids.add(ident)
                if not row['metadata_verified'] or meta['observed_utc'] >= row.get('metadata_observed_utc', ''):
                    row.update({k: meta.get(k) for k in FIELDS})
                    row.update(metadata_verified=True, cc_signal=meta['cc_signal'], metadata_observed_utc=meta['observed_utc'],
                        metadata_path=str(p.resolve()), metadata_sha256=sha(p),
                        source_status='CC_pending_acquisition_or_scene_check' if meta['cc_signal'] else 'permission_pending_reference_only')
            elif (folder/'metadata'/(ident+'_error.json')).exists(): errors.append(dict(batch=batch, video_id=ident))
            receipt = folder/'sources'/ident/'receipt.json'
            if receipt.exists():
                r = read(receipt); source = receipt.with_name('source.mp4')
                if sha(source) != r['source_sha256']: raise ValueError('Source hash mismatch')
                row['source_files'].append(dict(batch=batch, relative_path=f'{batch}/sources/{ident}/source.mp4',
                    staging_path=str(source.resolve()), source_sha256=r['source_sha256'], bytes=source.stat().st_size,
                    audio_available=r['audio_available'], receipt_sha256=sha(receipt)))
                row['source_status'] = 'file_acquired_visual_and_original_source_audit_pending'
    candidates = list(rows.values()); files = [f for r in candidates for f in r['source_files']]
    summary = dict(unique_video_candidates=len(candidates), new_video_ids=sum(not r['previously_discovered'] for r in candidates),
        previously_discovered_ids=sum(r['previously_discovered'] for r in candidates),
        publisher_ids=len({r.get('channel_id') for r in candidates if r.get('channel_id')}),
        metadata_verified_unique_videos=len(meta_ids), metadata_failure_records=len(errors),
        download_failure_records=len(download_errors),
        cc_signaled_unique_videos=sum(r['cc_signal'] for r in candidates),
        actual_new_source_files=len(files), acquired_unique_videos=sum(bool(r['source_files']) for r in candidates),
        acquired_publisher_ids=len({r.get('channel_id') for r in candidates if r['source_files']}),
        new_source_bytes=sum(f['bytes'] for f in files), query_successes=successes, queries_total=queries,
        independent_original_source_groups_verified=0, new_human_labels=0, optimizer_steps=0, scene_verified=0)
    out = base/'combined'; out.mkdir(exist_ok=True)
    write(out/'inventory.json', dict(schema='heel-combined-source-catalog-v49', summary=summary,
        candidates=candidates, metadata_errors=errors, download_errors=download_errors, titles_are_not_labels=True,
        public_url_is_not_license=True, prior_inputs_unchanged=True))
    lines = ['# 유튜브 원본 후보 수집 결과 v49', '',
        '일반 검색 32개와 공개 Creative Commons 필터 검색 12개를 합친 목록이다. 영상 ID로 중복을 제거했다.', '',
        '## 실제 수집 현황', '']
    lines += [f'- {k}: {v}' for k, v in summary.items()]
    lines += ['', '후보는 검색 관련성·촬영 방식·선수 수·힐훅 존재를 아직 확인하지 않은 자료도 포함한다. 검색 범주를 동작 정답으로 사용하지 않았다.',
        '채널 수와 파일 수는 독립 촬영 원본 수가 아니다. 같은 선수·체육관·재업로드·촬영 세션은 화면 검토 후 묶어야 한다.',
        '파일 확보 조건: 공개 CC 라이선스 표시 재확인, 15분 이내, 720p 이하, 파일당 120MiB 이하, 채널당 최대 2개. 후보 일부가 조건을 넘으면 링크로만 보관했다.',
        '기존 로컬 파일을 새로 확보한 파일로 세지 않았다. 새로 발견된 ID와 처음 다운로드한 파일도 서로 다른 수치다.',
        '일반 라이선스/라이선스 미확인 영상은 링크로만 저장했다. 접근 제한·로그인·유료 자료를 우회하지 않았다.',
        '다운로드된 파일도 BJJ 본 학습 데이터로 확정한 것은 아니다. 도메인·촬영·장면·권리 검토가 남아 있다.',
        '[YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en): CC BY 자료도 출처 표기와 권리 확인이 필요하다.',
        '일부 원본은 영상 전용이며 음성이 없다. 실제 파일 경로는 프로젝트의 `local_sources_D.json`과 `heel_downloaded_sources_v49.md`에 기록한다.', '',
        '## 실제 확보 파일', '']
    for r in candidates:
        if r['source_files']:
            lines.append(f"- [{r['title']}]({r['webpage_url']}) | {r['channel']} | {r['duration']}초 | CC 표시 확인 | 장면·독립 원본 미검토")
    lines += ['', '## 전체 후보', '', '| 번호 | 영상 | 채널 | 초 | 검색 범주(정답 아님) | 상세 조회 | 실제 파일 |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    clean = lambda v: str(v or '').replace('|', '/').replace('\n', ' ').replace('[', '(').replace(']', ')')
    for i, r in enumerate(candidates):
        lines.append(f"| {i+1} | [{clean(r['title'] or r['id'])}]({r['webpage_url']}) | {clean(r['channel'])} | {r.get('duration')} | {', '.join(r['query_strata'])} | {'CC signal' if r['cc_signal'] else 'standard/unknown' if r['metadata_verified'] else 'pending'} | {'acquired; scene pending' if r['source_files'] else 'not acquired'} |")
    lines += ['', '## 다음 선별', '',
        '1. 확보 파일의 단일 카메라·선수 두 명 조건과 팔-뒤꿈치 제어가 관찰되는지를 확인한다.',
        '2. 같은 촬영 안에서 제어·비제어 구간을 함께 추출한다. 힐훅 전용 제목도 영상 전체가 양성이라는 뜻은 아니다.',
        '3. 선수·체육관·촬영 세션·재업로드 중복을 묶은 뒤 새 평가 원본을 학습 전에 분리한다.',
        '4. AI 초안에 사람 수정을 적용하고 가림은 판단 불가로 남긴다. 제목에서 정답을 만들지 않는다.', '',
        '새 영상 학습·정답 제작은 이번 수집 단계에서 수행하지 않았다. 성능 개선·부상 예측을 주장하지 않는다.', '']
    content = '\n'.join(lines); report = out/'report.md'
    if report.exists() and report.read_text(encoding='utf-8') != content: raise ValueError('Sealed combined report differs')
    if not report.exists(): report.write_text(content, encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--base', type=Path, default=Path('output/heel_source_search_v49'))
    catalog(p.parse_args().base)
