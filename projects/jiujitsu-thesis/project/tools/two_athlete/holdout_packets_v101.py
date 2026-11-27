"""v101 new independent set packets (v79 format) for G81-G88 (one new CC channel each, adults only, live rolling/matches).
Per group: 1 athlete-pick frame (segment start) + 5 test keyframes evenly spaced in the ground segment.
Segments were chosen by viewing thumbnail sheets only (no pose/detection model output); see docs/followup3_results_v101.md.
Frames are decoded sequentially with OpenCV (same decoder as the dense tracking code). Never touches existing packets.
Output: data/derived/two_athlete/holdout_v101/packets/<G8x>/{manifest.json, packet_v79.json, frames/, reviewer_1.json, reviewer_2.json}"""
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
OUT = D/'holdout_v101/packets'
SRC = D/'holdout_v101/sources'
# group: (video_id, path, pick_s, test_start_s, test_end_s, attire, note)   -- chosen from 2-s thumbnail sheets only (v101)
GROUPS = {
    'G81': ('nxoLqZfS2EA', SRC/'nxoLqZfS2EA/source.mp4', 24, 26, 58, 'gi', 'adult women gi match, fixed camera'),
    'G82': ('Y0D2qjWux10', SRC/'Y0D2qjWux10/source.mp4', 40, 42, 118, 'no_gi', 'adult no-gi match, Great Falls MT'),
    'G83': ('dCiuMqVsdh8', SRC/'dCiuMqVsdh8/source.mp4', 1, 3, 36, 'no_gi', 'adult gym no-gi sparring (Korea), cut at 38 s excluded'),
    'G84': ('XRE0bBAnE48', SRC/'XRE0bBAnE48/source.mp4', 29, 31, 58, 'gi', 'adult purple-belt roll, after cut at ~28 s'),
    'G85': ('ypMzDNxuQuM', SRC/'ypMzDNxuQuM/source.mp4', 76, 78, 110, 'no_gi', 'NAGA adult no-gi match, close handheld; before cut at 112 s'),
    'G86': ('E98Esroe3yk', SRC/'E98Esroe3yk/source.mp4', 24, 26, 58, 'gi', 'adult gi tournament match, vertical video, other mats behind'),
    'G87': ('xGvLNTYPKvM', SRC/'xGvLNTYPKvM/source.mp4', 60, 62, 118, 'gi', 'adult gi tournament match, distant camera'),
    'G88': ('nThenpQVpL4', SRC/'nThenpQVpL4/source.mp4', 92, 93, 99, 'no_gi', 'adult no-gi match, between edit cuts at 90 and 100 s'),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    meta = {}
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
        manifest = dict(schema_version=2, source_sha256=sha(path), dataset_role='holdout_v101_independent_test', source_group=g, video_id=vid,
                        source_url='https://www.youtube.com/watch?v=' + vid, channel=m.get('channel'), license=m.get('license'), condition='holdout_live',
                        attire=attire, note=note, model_annotations_included=False,
                        selection=f'pick frame {pick}s + 5 evenly spaced test keyframes in {a}-{b}s; chosen from thumbnail sheets, no model output',
                        images=images)
        (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
        (out/'packet_v79.json').write_text(json.dumps(dict(schema='eval-annotation-v79', video_path=str(path), holdout='v101'), ensure_ascii=False), encoding='utf-8')
        blank = blank_review(manifest)
        for s in ('1', '2'): (out/f'reviewer_{s}.json').write_text(json.dumps(blank, ensure_ascii=False), encoding='utf-8')
        print(g, vid, [im['source_frame_index'] for im in images], flush=True)


if __name__ == '__main__':
    main()
