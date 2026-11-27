"""v96 hold-out packets (v79 annotation format) for 10 NEW groups G71-G80 (one channel each, all live rolling/matches).
Per group: 1 athlete-pick frame (segment start) + 5 test keyframes evenly spaced in the ground segment.
Segments were chosen by viewing thumbnail sheets only (no pose/detection model output); see docs/holdout_set_v96.md.
Frames are decoded sequentially with OpenCV (same decoder as the dense tracking code). Never touches existing packets.
Output: data/derived/two_athlete/holdout_v96/packets/<G7x>/{manifest.json, packet_v79.json, frames/, reviewer_1.json, reviewer_2.json}"""
import hashlib
import json
from pathlib import Path
import sys

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from landmark_review_v79 import blank_review

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
OUT = D/'holdout_v96/packets'
SRC = D/'holdout_v96/sources'
# group: (video_id, path, pick_s, test_start_s, test_end_s, attire, note)
GROUPS = {
    'G71': ('CaGuEzhiauc', D/'heel_youtube_collect_v75/retry_v73_gated/CaGuEzhiauc/source.mp4', 152, 156, 168, 'no_gi', 'ADCC Chicago Open match, seated guard exchange'),
    'G72': ('HLSa9ggMD-8', D/'heel_youtube_bulk_v73/gated/sources/HLSa9ggMD-8/source.mp4', 26, 40, 96, 'mixed', 'submission grappling challenge, ground scramble'),
    'G73': ('2T5l9p_zysU', D/'heel_youtube_collect_v75/retry_v73_gated/2T5l9p_zysU/source.mp4', 28, 40, 96, 'gi', '2012 Gracie Worlds match, guard/half guard'),
    'G74': ('kkDkVjgCSQA', SRC/'kkDkVjgCSQA/source.mp4', 14, 22, 58, 'no_gi', 'sub-only match, guard and leg entanglement'),
    'G75': ('I1O5dSosQYk', SRC/'I1O5dSosQYk/source.mp4', 284, 296, 336, 'no_gi', 'no-gi final, open guard'),
    'G76': ('ULW-nHoXLos', SRC/'ULW-nHoXLos/source.mp4', 21, 26, 55, 'no_gi', 'no-gi sparring, close handheld camera'),
    'G77': ('Bp5mNn6h4UA', SRC/'Bp5mNn6h4UA/source.mp4', 64, 72, 100, 'gi', 'European Championship final, distant camera'),
    'G78': ('9wNxaNkR4Uw', SRC/'9wNxaNkR4Uw/source.mp4', 60, 64, 79, 'gi', 'roll at Pan Am, handheld'),
    'G79': ('Y3yYqpo2gyE', SRC/'Y3yYqpo2gyE/source.mp4', 130, 146, 178, 'gi', 'blue-belt match, ground entanglement'),
    'G80': ('RLHIqUsAMVc', SRC/'RLHIqUsAMVc/source.mp4', 14, 20, 48, 'gi', 'gym sparring, other pairs in background'),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    meta = {}
    for d in (D/'segment_selection_v76/proposals.json',):
        for r in json.loads(d.read_text(encoding='utf-8'))['rows']: meta[r['video_id']] = r
    for p in SRC.glob('*/metadata.json'):
        m = json.loads(p.read_text(encoding='utf-8')); meta.setdefault(m.get('id') or p.parent.name, m)
    for g, (vid, path, pick, a, b, attire, note) in GROUPS.items():
        out = OUT/g
        if (out/'manifest.json').exists(): print(g, 'exists'); continue
        (out/'frames').mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS)
        times = [pick] + [a + (b - a) * k / 4 for k in range(5)]
        idxs = sorted({int(round(t * fps)) for t in times}); want = set(idxs); images = []; i = 0
        while i <= idxs[-1]:
            ok, f = cap.read()
            if not ok: break
            if i in want:
                name = f'{i:05d}.png'; cv2.imwrite(str(out/'frames'/name), f)
                images.append(dict(source_frame_index=i, decoded_pts_s=round(i / fps, 4), width=f.shape[1], height=f.shape[0], sha256=sha(out/'frames'/name),
                                   role='athlete_pick' if i == idxs[0] else 'test'))
            i += 1
        cap.release()
        m = meta.get(vid, {})
        manifest = dict(schema_version=2, source_sha256=sha(path), dataset_role='holdout_v96_independent_test', source_group=g, video_id=vid,
                        source_url='https://www.youtube.com/watch?v=' + vid, channel=m.get('channel'), license=m.get('license'), condition='holdout_live',
                        attire=attire, note=note, model_annotations_included=False,
                        selection=f'pick frame {pick}s + 5 evenly spaced test keyframes in {a}-{b}s; chosen from thumbnail sheets, no model output',
                        images=images)
        (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
        (out/'packet_v79.json').write_text(json.dumps(dict(schema='eval-annotation-v79', video_path=str(path), holdout='v96'), ensure_ascii=False), encoding='utf-8')
        blank = blank_review(manifest)
        for s in ('1', '2'): (out/f'reviewer_{s}.json').write_text(json.dumps(blank, ensure_ascii=False), encoding='utf-8')
        print(g, vid, [im['source_frame_index'] for im in images], flush=True)


if __name__ == '__main__':
    main()
