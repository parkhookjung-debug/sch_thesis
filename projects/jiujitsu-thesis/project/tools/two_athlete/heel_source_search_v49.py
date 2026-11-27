"""Resumable public YouTube source discovery, license-gated acquisition; no labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlparse, parse_qs

from heel_setup_geometry_probe_v1 import read, sha, write

QUERIES = [
    ('heel', 'BJJ inside heel hook technique partner'),
    ('heel', 'BJJ outside heel hook grip drill'),
    ('heel', 'heel hook Lachlan Giles demonstration'),
    ('heel', 'heel hook Craig Jones technique'),
    ('heel', 'heel hook Stephan Kesting drill'),
    ('heel', 'heel hook instruction creative commons BJJ'),
    ('heel', 'heel hook BJJ BattleBeetle'),
    ('heel', 'heel hook BJJ Strong For Life Method'),
    ('entanglement', 'BJJ ashi garami positional sparring'),
    ('entanglement', 'BJJ 50 50 leg lock transitions partner'),
    ('entanglement', 'BJJ inside sankaku saddle escape drill'),
    ('entanglement', 'BJJ leg entanglement entries drill'),
    ('other_foot', 'BJJ straight ankle lock technique partner'),
    ('other_foot', 'BJJ toe hold technique partner'),
    ('other_foot', 'BJJ kneebar technique partner'),
    ('other_foot', 'BJJ ankle lock drill creative commons'),
    ('sparring', 'BJJ leg lock positional sparring heel hook'),
    ('sparring', 'BJJ no gi rolling leg locks gym'),
    ('sparring', 'BJJ heel hook sparring training'),
    ('sparring', 'BJJ no gi sparring single camera'),
    ('competition', 'BJJ heel hook submission full match'),
    ('competition', 'ADCC heel hook match'),
    ('heel', '주짓수 힐훅 기술 드릴'),
    ('sparring', '주짓수 노기 하체 관절기 스파링'),
    ('heel', 'jiu jitsu heel hook finalizacao treino'),
    ('other_foot', 'jiu jitsu chave de pe treino'),
    ('heel', 'BJJ heel hook Creative Commons leg lock'),
    ('heel', 'BJJ heel hook DanTheWolfman'),
    ('other_foot', 'BJJ footlock Cobrinha drill'),
    ('entanglement', 'BJJ leg lock transitions creative commons'),
    ('sparring', 'BJJ leg lock sparring creative commons'),
    ('heel', 'BJJ heel hook hand fight heel exposure drill')
]
FIELDS = ('id', 'title', 'channel', 'channel_id', 'uploader_id', 'duration', 'license',
    'webpage_url', 'upload_date', 'availability', 'live_status', 'view_count', 'description')
VIDEO_ID = re.compile(r'^[A-Za-z0-9_-]{11}$')
SEEDS = [('n00pr7Cotvg', 'heel'), ('7k9gz9O2CWE', 'heel'),
    ('S46WqRwc9v4', 'heel'), ('VIq1R8__Bpg', 'other_foot')]


def video_id(url):
    if not isinstance(url, str): return None
    p = urlparse(url); host = (p.hostname or '').lower()
    if host in ('youtu.be', 'www.youtu.be'): ident = p.path.strip('/').split('/')[0]
    elif host in ('youtube.com', 'www.youtube.com', 'm.youtube.com'):
        parts = p.path.strip('/').split('/')
        ident = parse_qs(p.query).get('v', [None])[0] if p.path == '/watch' else (parts[1] if len(parts) > 1 and parts[0] in ('shorts', 'embed') else None)
    else: return None
    return ident if ident and VIDEO_ID.fullmatch(ident) else None


def ids_in(value):
    result = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ('video_id', 'youtube_id') and isinstance(v, str) and VIDEO_ID.fullmatch(v): result.add(v)
            if k == 'id' and isinstance(v, str) and VIDEO_ID.fullmatch(v) and any(video_id(value.get(n)) == v for n in ('url', 'webpage_url', 'source_url')): result.add(v)
            result.update(ids_in(v))
    elif isinstance(value, list):
        for v in value: result.update(ids_in(v))
    elif isinstance(value, str):
        ident = video_id(value)
        if ident: result.add(ident)
    return result


def known_inventory(root, stage):
    known = set(); local = set(); protected = {}
    for base in (root/'data', stage/'output'):
        for p in base.rglob('*.json'):
            if 'heel_source_search_v49' in p.parts: continue
            if p.name not in ('metadata.json', 'sources.json', 'inventory.json', 'source_manifest.json'): continue
            try: info = read(p)
            except (ValueError, OSError): continue
            known.update(ids_in(info))
            if p.name == 'metadata.json' and isinstance(info, dict) and VIDEO_ID.fullmatch(str(info.get('id', ''))):
                known.add(info['id'])
                if any(p.parent.glob('*.mp4')): local.add(info['id'])
    for store in ('heel_contrast_v41', 'heel_new_review_v38'):
        base = root/'data/annotations'/store
        for p in base.rglob('*.json'): protected[str(p)] = sha(p)
    for study in ('heel_contrast_ablation_v43', 'heel_guarded_residual_v47', 'heel_selective_v48'):
        base = root/'data/derived/two_athlete'/study
        for p in base.rglob('*'):
            if p.is_file() and (p.suffix in ('.npy', '.pt') or p.name in ('comparison.json', 'deployment_receipt.json')):
                protected[str(p)] = sha(p)
    return known, local, protected


def command(root, *args, timeout=150):
    node = Path('D:/node.exe')
    if not node.exists(): node = Path('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe')
    cmd = [str(root/'.venv/Scripts/python.exe'), '-B', '-m', 'yt_dlp', '--ignore-config',
        '--no-playlist', '--socket-timeout', '20', '--retries', '0', '--extractor-retries', '0',
        '--js-runtimes', 'node:'+str(node), *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
    if r.returncode: raise ValueError(r.stderr[-1400:])
    rows = [line for line in r.stdout.splitlines() if line.startswith('{')]
    if not rows: raise ValueError('No structured public response')
    return json.loads(rows[-1])


def eligible(row):
    title = (row.get('title') or '').lower(); duration = row.get('duration')
    if not isinstance(duration, (int, float)) or not 10 <= duration <= 1200: return False
    if row.get('live_status') in ('is_live', 'is_upcoming'): return False
    return not any(word in title for word in ('solo drill', 'at home', 'robot', 'rollbot', 'compilation', 'highlight', 'mma', 'ufc', 'sambo', 'self defense', 'self-defence'))


def choose_metadata(rows, budget):
    categories = list(dict.fromkeys(c for c, _ in QUERIES)); selected = []; used = set(); channels = Counter()
    for cap in (1, 2, 3):
        for _ in range(budget):
            added = False
            for category in categories:
                for row in rows:
                    channel = row.get('channel_id') or row.get('channel') or 'unknown'
                    if row['id'] in used or row['previously_discovered'] or category not in row['query_strata'] or not eligible(row) or channels[channel] >= cap: continue
                    selected.append(row['id']); used.add(row['id']); channels[channel] += 1; added = True
                    break
                if len(selected) == budget: return selected
            if not added: break
    return selected


def prepare(root, out, metadata_budget, download_budget):
    known, local, protected = known_inventory(root, Path(__file__).resolve().parent)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('search', 'metadata', 'sources'): (out/name).mkdir(exist_ok=True)
    write(out/'plan.json', dict(schema='heel-public-acquisition-v49', queries=QUERIES, results_per_query=20,
        metadata_budget=metadata_budget, download_budget=download_budget, known_ids=sorted(known), local_ids=sorted(local),
        protected=protected, created_utc=datetime.now(timezone.utc).isoformat(), code_sha256=sha(Path(__file__)),
        no_login=True, no_access_bypass=True, title_is_truth=False, optimizer_steps=0,
        download_rule='public Creative Commons license signal; <=900s, <=120MiB/file, <=2 files/publisher',
        redistributable_copyright_chain_certified=False))
    print(dict(prepared=True, queries=len(QUERIES), known_ids=len(known), local_ids=len(local)), flush=True)


def verify(out):
    plan = read(out/'plan.json')
    if sha(Path(__file__)) != plan['code_sha256']: raise ValueError('Search code changed after plan')
    if any(sha(Path(p)) != h for p, h in plan['protected'].items()): raise ValueError('Old labels/models changed')
    return plan


def search(root, out):
    plan = verify(out); rows = {}
    for index, (category, query) in enumerate(QUERIES):
        p = out/'search'/f'{index:02d}.json'; error = out/'search'/f'{index:02d}_error.json'
        if not p.exists() and not error.exists():
            try:
                raw = command(root, '--flat-playlist', '--dump-single-json', 'ytsearch20:'+query)
                entries = [{k: e.get(k) for k in FIELDS} for e in raw.get('entries', []) if isinstance(e, dict) and VIDEO_ID.fullmatch(str(e.get('id', '')))]
                write(p, dict(query=query, stratum=category, entries=entries, observed_utc=datetime.now(timezone.utc).isoformat()))
            except (ValueError, subprocess.TimeoutExpired) as e:
                write(error, dict(query=query, error=str(e), status='failed_no_access_bypass'))
        if not p.exists():
            print(dict(query=index+1, failed=True), flush=True); continue
        for entry in read(p)['entries']:
            ident = entry['id']
            if ident not in rows:
                rows[ident] = dict(entry, webpage_url='https://www.youtube.com/watch?v='+ident,
                    query_strata=[], queries=[], previously_discovered=ident in plan['known_ids'],
                    prior_local_file=ident in plan['local_ids'], scene_verified=False,
                    single_camera_verified=False, two_athletes_verified=False, human_truth=False,
                    source_group_status='pending_original_session_athlete_gym_audit', used_for_training=False)
            if category not in rows[ident]['query_strata']: rows[ident]['query_strata'].append(category)
            rows[ident]['queries'].append(query)
        print(dict(query=index+1, queries_total=len(QUERIES), unique_candidates=len(rows)), flush=True)
    for ident, category in SEEDS:
        if ident not in rows:
            rows[ident] = dict(id=ident, title=None, duration=None, channel=None, channel_id=None,
                webpage_url='https://www.youtube.com/watch?v='+ident, query_strata=[category], queries=['primary_web_discovery'],
                previously_discovered=ident in plan['known_ids'], prior_local_file=ident in plan['local_ids'],
                scene_verified=False, single_camera_verified=False, two_athletes_verified=False,
                human_truth=False, source_group_status='pending_original_session_athlete_gym_audit', used_for_training=False)
    candidates = list(rows.values()); selection = choose_metadata(candidates, plan['metadata_budget'])
    write(out/'discovery.json', dict(candidates=candidates, metadata_selection=selection,
        unique_videos=len(candidates), new_ids=sum(not r['previously_discovered'] for r in candidates),
        query_successes=sum((out/'search'/f'{i:02d}.json').exists() for i in range(len(QUERIES))),
        duplicate_search_hits=sum(len(r['queries'])-1 for r in candidates), actual_downloads=0,
        search_strata_are_not_labels=True, independent_sources_verified=0))
    verify(out)
    print(dict(search_complete=True, unique_videos=len(candidates), metadata_selected=len(selection)), flush=True)


def metadata(root, out):
    verify(out); discovery = read(out/'discovery.json')
    for index, ident in enumerate(discovery['metadata_selection']):
        p = out/'metadata'/(ident+'.json'); error = out/'metadata'/(ident+'_error.json')
        if not p.exists() and not error.exists():
            try:
                raw = command(root, '--skip-download', '--dump-single-json', 'https://www.youtube.com/watch?v='+ident)
                if raw.get('id') != ident: raise ValueError('Response ID mismatch')
                write(p, dict({k: raw.get(k) for k in FIELDS}, observed_utc=datetime.now(timezone.utc).isoformat(),
                    cc_signal='creative commons' in str(raw.get('license') or '').lower(), visual_review_complete=False))
            except (ValueError, subprocess.TimeoutExpired) as e:
                write(error, dict(video_id=ident, error=str(e), downloaded=False))
        info = read(p) if p.exists() else {}
        print(dict(metadata=index+1, total=len(discovery['metadata_selection']), id=ident,
            channel=info.get('channel'), cc_signal=info.get('cc_signal'), ok=p.exists()), flush=True)
    verify(out)


def acquire(root, out):
    plan = verify(out); candidates = read(out/'discovery.json')['candidates']; channels = Counter(); attempts = 0
    for row in candidates:
        p = out/'metadata'/(row['id']+'.json')
        if not p.exists(): continue
        meta = read(p); channel = meta.get('channel_id') or meta.get('channel')
        duration = meta.get('duration')
        if not meta['cc_signal'] or not eligible(meta) or duration > 900 or row['prior_local_file'] or not channel or channels[channel] >= 2: continue
        if attempts >= plan['download_budget']: break
        attempts += 1; channels[channel] += 1
        folder = out/'sources'/row['id']; folder.mkdir(parents=True, exist_ok=True)
        receipt = folder/'receipt.json'; error = folder/'error.json'; source = folder/'source.mp4'
        if receipt.exists():
            r = read(receipt)
            if sha(source) != r['source_sha256']: raise ValueError('Acquired source changed')
            continue
        if error.exists(): continue
        try:
            raw = command(root, '--no-progress', '--no-overwrites', '--max-filesize', '120M',
                '--fragment-retries', '0', '-f',
                'bestvideo[vcodec^=avc1][height<=720][width<=1280]/bestvideo[ext=mp4][height<=720][width<=1280]/best[ext=mp4][height<=720]',
                '-o', source, '--print-json', meta['webpage_url'], timeout=300)
            if raw['id'] != row['id'] or raw.get('channel_id') != meta['channel_id'] or raw.get('license') != meta['license']:
                raise ValueError('Publisher/license changed')
            if not source.exists() or not 0 < source.stat().st_size <= 120*1024*1024: raise ValueError('File absent or over budget')
            probe = subprocess.run([str(root/'tools/ffmpeg/bin/ffprobe.exe'), '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(source)], capture_output=True, text=True, timeout=60)
            if probe.returncode: raise ValueError('Source probe failed')
            actual = json.loads(probe.stdout); videos = [s for s in actual['streams'] if s['codec_type'] == 'video']
            if len(videos) != 1 or not 1 <= float(actual['format']['duration']) <= 905: raise ValueError('Video stream/duration invalid')
            write(folder/'metadata.json', {k: raw.get(k) for k in FIELDS})
            write(folder/'probe.json', actual)
            write(receipt, dict(video_id=row['id'], source_sha256=sha(source), bytes=source.stat().st_size,
                metadata_sha256=sha(folder/'metadata.json'), probe_sha256=sha(folder/'probe.json'),
                source_url=meta['webpage_url'], attribution_author=meta['channel'], license_signal=meta['license'],
                local_intended_use='motion research; no republication', copyright_chain_certified=False,
                audio_available=any(s['codec_type']=='audio' for s in actual['streams']),
                scene_verified=False, two_athletes_verified=False, single_camera_verified=False,
                human_truth=False, used_for_training=False, access_bypass=False))
            print(dict(downloaded=row['id'], channel=meta['channel'], bytes=source.stat().st_size), flush=True)
        except (ValueError, KeyError, subprocess.TimeoutExpired) as e:
            write(error, dict(video_id=row['id'], error=str(e), eligible_for_training=False,
                partial_file_may_exist=source.exists(), no_access_bypass=True))
            print(dict(download_failed=row['id']), flush=True)
    verify(out)


def finalize(out):
    plan = verify(out); discovery = read(out/'discovery.json'); rows = []
    for entry in discovery['candidates']:
        row = dict(entry); ident = row['id']; p = out/'metadata'/(ident+'.json'); folder = out/'sources'/ident
        row.update(metadata_verified=p.exists(), license_status='not_checked', cc_signal=False,
            new_local_source=False, source_status='link_candidate_metadata_pending', local_source=None)
        if p.exists():
            meta = read(p)
            for key in FIELDS: row[key] = meta.get(key)
            row.update(cc_signal=meta['cc_signal'], metadata_sha256=sha(p),
                license_status='CC_signal_requires_original_rights_audit' if meta['cc_signal'] else 'permission_pending_reference_only',
                source_status='CC_pending_download' if meta['cc_signal'] else 'reference_only_not_downloaded')
        if (folder/'receipt.json').exists():
            receipt = read(folder/'receipt.json')
            if sha(folder/'source.mp4') != receipt['source_sha256']: raise ValueError('Source hash differs')
            row.update(new_local_source=True, local_source=str((folder/'source.mp4').resolve()),
                source_sha256=receipt['source_sha256'], source_status='downloaded_pending_visual_source_audit')
        elif (folder/'error.json').exists(): row['source_status'] = 'download_failed_not_training_data'
        rows.append(row)
    summary = dict(unique_video_candidates=len(rows), new_video_ids=sum(not r['previously_discovered'] for r in rows),
        publisher_ids=len({r.get('channel_id') for r in rows if r.get('channel_id')}),
        metadata_verified=sum(r['metadata_verified'] for r in rows),
        metadata_failures=len(list((out/'metadata').glob('*_error.json'))),
        cc_signaled=sum(r['cc_signal'] for r in rows), actual_new_source_files=sum(r['new_local_source'] for r in rows),
        new_source_bytes=sum((out/'sources'/r['id']/'source.mp4').stat().st_size for r in rows if r['new_local_source']),
        query_successes=discovery['query_successes'], queries_total=len(QUERIES),
        independent_original_source_groups_verified=0, new_human_labels=0, optimizer_steps=0,
        scene_verified=0, source_group_audit_pending=True)
    write(out/'inventory.json', dict(schema='heel-source-inventory-v49', summary=summary, candidates=rows,
        prior_input_hashes_preserved=True, titles_are_not_labels=True, public_url_is_not_license=True))
    lines = ['# 유튜브 원본 수집 v49', '',
        '링크 후보, 메타데이터 확인, 실제 원본 파일 확보를 구분한 목록이다. 제목·검색 분류는 정답이 아니다.', '',
        '## 수집 현황', '']
    lines += [f'- {k}: {v}' for k, v in summary.items()]
    lines += ['', '후보 채널 수는 독립 원본 수가 아니다. 재업로드·선수·체육관·촬영 세션 중복과 단일 카메라·선수 두 명 조건은 아직 화면 확인 전이다.',
        'Creative Commons 표시는 다운로드 시 재확인했다. 원 게시자의 권리 보유와 논문 내 재배포 허가는 별도로 확인해야 한다.',
        '일반 라이선스/미확인 영상은 링크로만 보관했다. 로그인·접근 제한 우회는 하지 않았다.',
        '새 파일은 가공 클립이 아닌 게시된 영상 스트림이다. 일부는 영상 전용이라 음성이 없으며 멀티모달 탭 실험에는 쓸 수 없다.',
        '기존 답지·모델을 보존했으며 새 영상 학습이나 정답 제작은 아직 하지 않았다.', '',
        '## 확보된 파일', '']
    for r in rows:
        if r['new_local_source']:
            lines.append(f"- [{r['title']}]({r['webpage_url']}) | {r['channel']} | {r['duration']}초 | `{r['id']}/source.mp4` | 장면·세션 미검토")
    lines += ['', '## 전체 후보 목록', '', '| 번호 | 영상 | 채널 | 초 | 검색 범주(정답 아님) | 상태 |', '| --- | --- | --- | --- | --- | --- |']
    def clean(value): return str(value or '').replace('|', '/').replace('\n', ' ')
    for i, r in enumerate(rows):
        title = clean(r['title'] or r['id']).replace('[', '(').replace(']', ')')
        lines.append(f"| {i+1} | [{title}]({r['webpage_url']}) | {clean(r['channel'])} | {r.get('duration')} | {', '.join(r['query_strata'])} | {r['source_status']}{'; prior discovery' if r['previously_discovered'] else ''} |")
    lines += ['', '## 다음 선별 순서', '',
        '1. 새로 확보된 파일에서 공격자 팔-발뒤꿈치 관계가 보이는 구간을 찾고 단일 카메라/선수 두 명 조건을 확인한다.',
        '2. 같은 촬영 세션의 제어·비제어 구간을 함께 구성한다. 파일 수를 독립 표본 수로 세지 않는다.',
        '3. 선수·체육관·재업로드 중복을 묶은 다음 새 평가 원본을 봉인한다.',
        '4. AI 초안과 사람 수정으로 정답을 만들되, 가림은 판단 불가로 남긴다.', '',
        '이 목록은 후보 수집 결과이며 학습 성능 향상·힐훅 존재·부상 위험 검증 결과가 아니다.', '']
    text = '\n'.join(lines); report = out/'report.md'
    if report.exists() and report.read_text(encoding='utf-8') != text: raise ValueError('Final report changed')
    if not report.exists(): report.write_text(text, encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--action', choices=['prepare', 'search', 'metadata', 'acquire', 'finalize'], required=True)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU')); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--metadata-budget', type=int, default=90); p.add_argument('--download-budget', type=int, default=12)
    a = p.parse_args()
    if not 1 <= a.metadata_budget <= 200 or not 0 <= a.download_budget <= 24: raise ValueError('Bounded budget required')
    if a.action == 'prepare': prepare(a.root, a.output, a.metadata_budget, a.download_budget)
    elif a.action == 'search': search(a.root, a.output)
    elif a.action == 'metadata': metadata(a.root, a.output)
    elif a.action == 'acquire': acquire(a.root, a.output)
    else: finalize(a.output)
