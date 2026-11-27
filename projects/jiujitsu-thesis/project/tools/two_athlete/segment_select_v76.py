"""v76 segment proposal, source grouping and uniform keyframe extraction from the automatic scan (proxies only)."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess

import heel_youtube_collect_v75 as v75
from segment_scan_v76 import DERIVED, FFMPEG, ROOT, sources

OUT = DERIVED/'segment_selection_v76'
KEY = DERIVED/'eval_keyframes_v76'
MIN_SEG = 8.0          # seconds
MAX_WINDOW = 60.0      # longer runs: the 60 s window with the highest box-overlap fraction (automatic, not viewed)
N_KEY = 10


def area(b): return max(0., b[2]-b[0])*max(0., b[3]-b[1])


def ios(a, b):
    ix = max(0., min(a[2], b[2])-max(a[0], b[0])); iy = max(0., min(a[3], b[3])-max(a[1], b[1]))
    return ix*iy/max(1., min(area(a), area(b)))


def sample_features(s, W, H):
    people = sorted(s['people'], key=lambda p: -area(p['box']))
    main = [p for p in people[:2] if area(p['box']) >= 0.015*W*H]
    f = dict(two=len(main) == 2, ios=0., bg=0, referee_like=0, hidden_lower=0)
    if len(main) == 2:
        f['ios'] = ios(main[0]['box'], main[1]['box'])
        ref = area(main[1]['box'])
        others = [p for p in people[2:] if area(p['box']) >= max(0.25*ref, 0.005*W*H)]
        f['bg'] = len(others)
        f['referee_like'] = sum((p['box'][3]-p['box'][1]) > 1.6*(p['box'][2]-p['box'][0]) for p in others)
        if f['ios'] >= 0.3:
            f['hidden_lower'] = sum(k[2] < 0.3 for p in main for k in (p['lower'] or []))
    return f


def runs(scan):
    W, H = scan['width'], scan['height']; S = scan['samples']
    feats = [dict(t=s['t'], **sample_features(s, W, H)) for s in S]
    dur = S[-1]['t']+1 if S else 0
    bounds = [0.]+sorted(c for c in scan['cuts'])+[dur]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        shot = [f for f in feats if a+0.5 <= f['t'] < b-0.5]
        cur = []; gap = 0
        for f in shot+[None]:
            if f is not None and (f['two'] or (cur and gap < 1)):
                gap = 0 if f['two'] else gap+1
                cur.append(f); continue
            while cur and not cur[-1]['two']: cur.pop()
            if cur and cur[-1]['t']-cur[0]['t']+1 >= MIN_SEG: out.append(cur)
            cur = []; gap = 0
    segs = []
    for r in out:
        if r[-1]['t']-r[0]['t']+1 > MAX_WINDOW:
            n = int(MAX_WINDOW); best = max(range(len(r)-n+1), key=lambda i: (sum(x['ios'] >= 0.3 for x in r[i:i+n]), -i))
            r = r[best:best+n]
        m = len(r)
        segs.append(dict(start_s=r[0]['t'], end_s=r[-1]['t']+1, duration_s=r[-1]['t']+1-r[0]['t'],
            two_main_frac=round(sum(x['two'] for x in r)/m, 3), overlap_frac=round(sum(x['ios'] >= 0.3 for x in r)/m, 3),
            mean_ios=round(sum(x['ios'] for x in r)/m, 3), background_frac=round(sum(x['bg'] > 0 for x in r)/m, 3),
            referee_like_frac=round(sum(x['referee_like'] > 0 for x in r)/m, 3),
            hidden_lower_in_overlap_frac=round(sum(x['hidden_lower'] >= 2 for x in r)/m, 3)))
    return segs


def score(seg):
    return seg['overlap_frac']*2 + seg['two_main_frac'] - seg['background_frac'] + min(seg['duration_s'], 60)/60


def propose():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = json.loads((DERIVED/'heel_youtube_collect_v75/inventory.json').read_text(encoding='utf-8'))
    dup = {i: k for k, ids in inv['duplicate_groups'].items() for i in ids}
    rows = []
    for src in sources():
        sp = OUT/'scan'/(src['video_id']+'.json')
        if not sp.exists(): print(dict(missing_scan=src['video_id'])); continue
        scan = json.loads(sp.read_text(encoding='utf-8'))
        meta = src['meta']; group_kind, _ = v75.relevance(meta, [])
        flags = v75.flags(meta)
        segs = runs(scan)
        for j, s in enumerate(segs):
            s.update(segment_id=f"{src['video_id']}_s{j:02d}", score=round(score(s), 3))
        rows.append(dict(video_id=src['video_id'], origin=src['origin'], path=src['path'], title=meta.get('title'),
            channel=meta.get('channel'), channel_id=meta.get('channel_id'), upload_date=meta.get('upload_date'),
            license=meta.get('license'), duration=meta.get('duration'), width=scan['width'], height=scan['height'],
            native_fps=scan['native_fps'], cuts=len(scan['cuts']), title_group=group_kind or 'unclear', title_flags=flags,
            dup_key=dup.get(src['video_id']), source_sha256=src['receipt']['source_sha256'], segments=segs))
    # source groups: channel; cross-channel duplicate keys merge groups
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x: x = parent[x]
        return x
    for r in rows:
        find('ch:'+str(r['channel_id']))
        if r['dup_key']: parent[find('ch:'+str(r['channel_id']))] = find('dup:'+r['dup_key'])
    names = {}
    for r in rows:
        root = find('ch:'+str(r['channel_id']))
        names.setdefault(root, f'G{len(names)+1:02d}')
        r['source_group'] = names[root]
    json.dump(dict(rows=rows, rule=dict(min_segment_s=MIN_SEG, max_window_s=MAX_WINDOW, main_person_min_area=0.015,
        overlap_ios=0.3, sample_fps=1.0, proxy_only=True)), open(OUT/'proposals.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(OUT/'segments_all_v76.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['source_group', 'segment_id', 'video_id', 'channel', 'title_group', 'start_s', 'end_s', 'duration_s', 'two_main_frac',
                    'overlap_frac', 'hidden_lower_in_overlap_frac', 'background_frac', 'referee_like_frac', 'score', 'video_cuts', 'title_flags', 'title', 'url'])
        for r in rows:
            for s in r['segments']:
                w.writerow([r['source_group'], s['segment_id'], r['video_id'], r['channel'], r['title_group'], s['start_s'], s['end_s'], s['duration_s'],
                            s['two_main_frac'], s['overlap_frac'], s['hidden_lower_in_overlap_frac'], s['background_frac'], s['referee_like_frac'],
                            s['score'], r['cuts'], ';'.join(r['title_flags']), r['title'], 'https://www.youtube.com/watch?v='+r['video_id']])
    groups = defaultdict(list)
    for r in rows: groups[r['source_group']].append(r)
    print(dict(videos=len(rows), with_segments=sum(bool(r['segments']) for r in rows), segments=sum(len(r['segments']) for r in rows),
               groups=len(groups), groups_with_segments=sum(any(r['segments'] for r in g) for g in groups.values())))


def frames_at(path, times, folder, fps):
    """Decode exact frames by index (round(t*fps)) and save PNG named by source frame index."""
    folder.mkdir(parents=True, exist_ok=True); out = []
    for t in times:
        idx = int(round(t*fps)); pts = idx/fps; target = folder/f'{idx:05d}.png'
        if not target.exists():
            subprocess.run([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-ss', f'{pts:.4f}', '-i', path, '-frames:v', '1', str(target)],
                           check=True, timeout=120)
        out.append(dict(source_frame_index=idx, decoded_pts_s=round(pts, 4)))
    return out


def sheet(images, target, label):
    from PIL import Image, ImageDraw
    thumbs = [Image.open(p).convert('RGB') for p in images]
    w = 384; h = int(thumbs[0].height*w/thumbs[0].width)
    canvas = Image.new('RGB', (w*5, h*2+24), 'white'); d = ImageDraw.Draw(canvas); d.text((4, 4), label, fill='black')
    for i, im in enumerate(thumbs):
        canvas.paste(im.resize((w, h)), ((i % 5)*w, 24+(i//5)*h)); d.text(((i % 5)*w+4, 26+(i//5)*h), str(i), fill='yellow')
    canvas.save(target)


def keyframes(choice_file):
    """choice_file: JSON list of {source_group, segment_id} chosen per group (automatic score order, then visual screen)."""
    prop = json.loads((OUT/'proposals.json').read_text(encoding='utf-8'))
    seg = {s['segment_id']: (r, s) for r in prop['rows'] for s in r['segments']}
    vids = {r['video_id']: r for r in prop['rows']}
    for c in json.loads(Path(choice_file).read_text(encoding='utf-8')):
        if 'start_s' in c:   # trimmed window set after visual screening (edit/cut removal only)
            r = vids[c['video_id']]; s = dict(start_s=c['start_s'], end_s=c['end_s'], duration_s=c['end_s']-c['start_s'])
        else:
            r, s = seg[c['segment_id']]
        times = [s['start_s']+(i+0.5)*s['duration_s']/N_KEY for i in range(N_KEY)]
        folder = KEY/'frames'/c['source_group']/c['segment_id']
        info = frames_at(r['path'], times, folder, r['native_fps'])
        sheet([folder/f"{x['source_frame_index']:05d}.png" for x in info], KEY/'sheets'/f"{c['source_group']}_{c['segment_id']}.jpg",
              f"{c['source_group']} {c['segment_id']} {r['channel']} | {str(r['title'])[:80]}")
        print(c['segment_id'], len(info), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--action', choices=('propose', 'keyframes'), required=True); a.add_argument('--choices')
    x = a.parse_args()
    (KEY/'sheets').mkdir(parents=True, exist_ok=True)
    propose() if x.action == 'propose' else keyframes(x.choices)
