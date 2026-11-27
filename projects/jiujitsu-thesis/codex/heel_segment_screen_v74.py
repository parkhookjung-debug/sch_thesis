"""Source screening only: no training labels or model comparison scores."""
import argparse
from collections import Counter
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from heel_setup_geometry_probe_v1 import read, sha, write
from heel_youtube_bulk_v73 import check

ROOT = Path('D:/Assign/JIUJITSU')
BASE = Path('output/heel_segment_screen_v74')
PARENT = Path('output/heel_youtube_bulk_v73')
LOCAL_IDS = ('34ntKPdr2mQ', 'j_e-4SRIXMg', 'mO98kERR_EA', 'TyMzzFlP3kg')


def times(duration):
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Finite positive duration required')
    return [duration*i/13 for i in range(1,13)]


def validate(rows):
    ids = [r['video_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source')
    for r in rows:
        if r['expert_verified'] or r['used_for_training'] or r['joint_GT'] or r['continuity_verified']:
            raise ValueError('Screening cannot become ground truth or certified continuity')
        duration = r['duration_s']
        for start, end in r['candidate_windows_s']:
            if not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in (start,end)):
                raise ValueError('Invalid time')
            if not 0 <= start < end <= duration:
                raise ValueError('Window out of range')
        if r['tap_time_s'] is not None or r['release_time_s'] is not None:
            raise ValueError('Sparse stills do not establish tap/release times')
    return True


def dense():
    check(PARENT)
    base = BASE/'local_sheets'; base.mkdir(parents=True,exist_ok=True)
    parent = ROOT/'data/derived/two_athlete/heel_youtube_bulk_v73'
    indexed = {r['video_id']:r for r in read(parent/'local_sources_D.json')['sources']}
    records = []
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    for ident in LOCAL_IDS:
        row = indexed[ident]; video = Path(row['local_source'])
        if sha(video) != row['source_sha256']:
            raise ValueError('Source changed')
        duration = float(read(video.with_name('probe.json'))['format']['duration'])
        sample_times = times(duration)
        page = Image.new('RGB',(1536,790),'white'); draw = ImageDraw.Draw(page)
        draw.text((8,8),ident+' | Sparse source screening only, NOT joint truth or exact event timing',font=font,fill='black')
        for i,t in enumerate(sample_times):
            result = subprocess.run([str(ROOT/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-threads','2',
                '-ss',str(t),'-i',str(video),'-frames:v','1','-vf',
                'scale=384:216:force_original_aspect_ratio=decrease,pad=384:216:(ow-iw)/2:(oh-ih)/2',
                '-an','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],capture_output=True,timeout=60)
            if result.returncode or len(result.stdout) != 384*216*3:
                raise ValueError('Frame decode failed')
            image = Image.fromarray(np.frombuffer(result.stdout,np.uint8).reshape(216,384,3))
            x,y = (i%4)*384,40+(i//4)*246
            draw.text((x+8,y),f'{t:.1f}s (approximate seek)',font=font,fill='black')
            page.paste(image,(x,y+24))
        dest = base/(ident+'.png')
        if dest.exists():
            with Image.open(dest) as old:
                if not np.array_equal(np.asarray(old),np.asarray(page)):
                    raise ValueError('Sheet changed')
        else:
            page.save(dest)
        records.append(dict(video_id=ident,source_sha256=row['source_sha256'],duration_s=duration,
            sample_times_s=sample_times,sheet_sha256=sha(dest),samples=12,exact_frame_indices_known=False))
        print(dict(video_id=ident,decoded=12),flush=True)
    write(BASE/'dense_receipt.json',dict(sources=records,decoded_frames=48,code_sha256=sha(Path(__file__)),
        model_inference_runs=0,optimizer_steps=0,joint_annotations=0))
    check(PARENT)


def finalize():
    check(PARENT)
    rows = read(BASE/'screening_notes.json')['sources']; validate(rows)
    upstream = read(PARENT/'gated/inventory.json')
    indexed = {r['id']:r for r in upstream['candidates']}
    evidence = {}
    for r in rows:
        if r['video_id'] not in indexed:
            raise ValueError('Not in the frozen candidate pool')
        r['source_url'] = 'https://www.youtube.com/watch?v='+r['video_id']
        r['publisher'] = indexed[r['video_id']]['channel']
        for name in r['evidence_files']:
            path = BASE/name
            if not path.is_file():
                raise ValueError('Missing evidence')
            evidence[name] = sha(path)
    dense_receipt = read(BASE/'dense_receipt.json')
    if set(LOCAL_IDS) != {r['video_id'] for r in dense_receipt['sources']}:
        raise ValueError('Local source mismatch')
    summary = dict(screened_source_ids=len(rows),browser_screened_source_ids=sum(r['mode']=='browser' for r in rows),
        local_screened_source_ids=sum(r['mode']=='native_file' for r in rows),
        candidate_windows=sum(len(r['candidate_windows_s']) for r in rows),
        local_decoded_frames=dense_receipt['decoded_frames'],
        browser_screenshots_saved=len(list((BASE/'screenshots').glob('*.jpg'))),
        primary_groups_independently_verified=0,expert_confirmed_heel_hook_windows=0,
        joint_annotations=0,model_inference_runs=0,optimizer_steps=0)
    write(BASE/'results.json',dict(summary=summary,sources=rows,evidence_sha256=evidence,
        groups_provisional=True,splits_assigned=False,category_counts=dict(Counter(r['category'] for r in rows)),
        screening_notes_sha256=sha(BASE/'screening_notes.json'),
        parent_summary_sha256=sha(PARENT/'collection_summary.json'),
        prior_models_and_answers_unchanged=True))
    lines = ['# v74: 힐훅 및 하체 얽힘 실제 장면 선별', '',
        '주제 유지: 단일 카메라 주짓수 힐훅 영상에서 가림 수준별 RTMW 하체 관절 정확도와 분석 가능성 평가.', '',
        '## 이번에 한 일', ''] + [f'- {k}: {v}' for k,v in summary.items()]
    lines += ['', '## 연구상 구분', '',
        '브라우저 재생 화면과 로컬 원본 샘플을 AI 보조자가 직접 확인한 예비 선별 기록이다.',
        '연속 구간 후보는 사람이 다시 볼 범위이며 그 범위 전체의 힐훅·컷 없음·가림 수준 정답은 아니다.',
        '브라우저 화면의 표시는 초 단위 근사치다. 탐색 후 프레임 갱신 지연이 있을 수 있어 프레임 정답으로 사용하지 않는다.',
        '브라우저 스크롤로 플레이어 일부가 가려지는 것과 원 영상의 신체 잘림을 혼동하면 안 된다.',
        '브라우저 스크린샷은 선별 증거만이며 RTMW 입력·원본 다운로드·학습 데이터로 사용하지 않았다.',
        '일반 라이선스 후보는 링크 검토 자료다. 원본 사용 권리와 원 게시자·재업로드 관계는 별도 확인해야 한다.',
        '모든 후보는 미분할 상태다. 같은 영상의 여러 구간을 독립 촬영 사례로 세지 않는다.',
        '탭·해제 시점, 실제 부상, 회전 토크, 부상 예방 효과는 측정하지 않았다.', '',
        '## 영상별 후보 구간', '']
    for r in rows:
        lines += [f"### {r['video_id']} | {r['publisher']}",
                  f"분류: {r['category']} / 확인 방식: {r['mode']}", r['observation']]
        for start,end in r['candidate_windows_s']:
            lines.append(f"- [후보 {start:g}~{end:g}초]({r['source_url']}&t={int(start)}) | 연속성·기술 확정 검토 전")
        if not r['candidate_windows_s']:
            lines.append('- 힐훅 주 분석 구간은 지정하지 않음. 비교/보조 자료로 보존.')
        lines += [f"주의: {r['limitations']}", '']
    lines += ['## 다음 평가에 사용할 원칙', '',
        '1. 힐훅 시범이 보이는 주 분석 후보부터 실제 연속 구간을 확인한다.',
        '2. 심판·배경 인물·컷 전환·가까운 그립 구도를 독립 평가 조건으로 분리한다.',
        '3. 확보된 발목락·일반 얽힘은 힐훅 양성으로 바꾸지 않고 비교 자료로 사용한다.',
        '4. 원본 프레임과 시간축을 확보한 뒤 선수별 보이는 무릎·발목만 답지로 표시한다.',
        '5. 보이지 않는 관절·선수 소유권 불확실 구간은 추측 정답을 만들지 않는다.', '']
    target = BASE/'report.md'; content = ('\n'.join(lines)).encode('utf-8')
    if target.exists() and target.read_bytes() != content:
        raise ValueError('Report already sealed')
    if not target.exists():
        target.write_bytes(content)
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action',choices=('dense','finalize'))
    args = parser.parse_args()
    (dense if args.action=='dense' else finalize)()
