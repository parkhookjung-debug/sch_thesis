"""Build a heel-hook title shortlist without treating text as motion truth."""
from collections import Counter
from pathlib import Path
import re

from heel_setup_geometry_probe_v1 import read, sha, write
from heel_youtube_bulk_v73 import clean
from heel_youtube_relevance_v73 import normalized

HEEL = re.compile(r'heel\s*hook|heelhook|calcanhar|힐\s*훅|뒤꿈치')
EDITED = re.compile(r'breakdown|highlights|compilation|explained|commentary|analysis')


def select(rows, limit=60, channel_cap=3):
    chosen = []
    channels = Counter()
    for row in sorted(rows, key=lambda r: (
            bool(EDITED.search(normalized(r['title']))),
            not r['metadata_verified'],
            not 30 <= float(r.get('duration') or 0) <= 900, r['id'])):
        channel = row.get('channel_id') or row['id']
        if channels[channel] >= channel_cap:
            continue
        chosen.append(row)
        channels[channel] += 1
        if len(chosen) == limit:
            break
    return chosen


def build(base):
    inventory = base / 'gated/inventory.json'
    rows = [r for r in read(inventory)['candidates'] if HEEL.search(normalized(r['title']))]
    triage = {r['video_id']:r for r in read(base/'sample_triage.json')['sources']}
    rows = [r for r in rows if triage.get(r['id'], {}).get('category') !=
            'exclude_from_primary_pending_full_review']
    priority = select(rows)
    write(base/'heel_title_shortlist.json', dict(
        candidates=rows, priority_video_ids=[r['id'] for r in priority],
        title_matches=len(rows), channels=len({r['channel_id'] for r in rows if r.get('channel_id')}),
        selection_code_sha256=sha(Path(__file__)), inventory_sha256=sha(inventory),
        sparse_triage_sha256=sha(base/'sample_triage.json'),
        motion_confirmed=False, independent_originals_verified=0, model_training_steps=0))
    for name, selected in (('heel_title_candidates.md', rows), ('heel_priority.md', priority)):
        lines = ['# v73: 힐훅 제목 중심 신규 영상 후보', '',
                 f'제목상 후보 {len(rows)}개 중 이 문서에 {len(selected)}개를 수록했다.',
                 '제목 선별만 했으며 실제 힐훅 동작·단일 카메라·선수 두 명·독립 원본의 확인은 아니다.',
                 '목록은 링크 자료다. 상세 조회 여부와 파일 확보 여부를 별도 표시한다.',
                 '우선 목록은 채널당 최대 3개로 다양성을 확보했다. 라이선스가 곧 품질 점수는 아니다.',
                 '샘플에서 설명 장면만 확인된 로컬 영상은 이 우선 후보군에서 제외했다.', '',
                 '| 번호 | 영상 | 채널 | 길이(초) | 상세 조회 | 로컬 파일 |',
                 '| --- | --- | --- | ---: | --- | --- |']
        for index, row in enumerate(selected, 1):
            lines.append(f"| {index} | [{clean(row['title'])}](https://www.youtube.com/watch?v={row['id']}) "
                         f"| {clean(row.get('channel', ''))} | {row.get('duration', '')} "
                         f"| {'확인' if row['metadata_verified'] else '대기'} "
                         f"| {'있음' if row.get('local_source') else '없음'} |")
        target = base/name
        content = ('\n'.join(lines)+'\n').encode('utf-8')
        if target.exists() and target.read_bytes() != content:
            raise ValueError('Shortlist already sealed')
        if not target.exists():
            target.write_bytes(content)
    print(dict(heel_title_candidates=len(rows), priority=len(priority)), flush=True)


if __name__ == '__main__':
    build(Path('output/heel_youtube_bulk_v73'))
