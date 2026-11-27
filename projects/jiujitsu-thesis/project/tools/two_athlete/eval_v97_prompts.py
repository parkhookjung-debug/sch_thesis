"""v97 (.venv): one-time athlete pick at each group's FIRST keyframe -> SAM 2 prompts (protocol v97 section 3A).
The pick is the v90 `click_pair` (instance pair closest to that keyframe's labelled joints = simulated one-time click; this is
the only use of labels, at the pick frame only, exactly as in v90/v94). Prompts = the picked RTMW instances' body keypoints
(COCO-17, score >= 0.3): own = positive, opponent = negative. Also lists the frames to propagate through.
dev: YouTube 25 groups (v88 merged labels, track_v90 dense frame list). harmony: 25 test sequences (pseudo-GT, all cam01 frames
between first and last keyframe fetched by eval_v97_harmony_fetch).
Output: data/derived/two_athlete/nolabel_v97/prompts/{dev,harmony}/<group>.json"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v78 as e8
import eval_v79 as e9
import box_fix_v88 as BF
import track_link_v90 as T

D = T.D
OUT = D/'nolabel_v97/prompts'
HARM_ANN = D/'harmony_external_v82/annotations'
HARM_PK = D/'eval_keyframes_h82/packets'
HARM_DENSE = D.parent.parent/'external/harmony4d_v97_dense'
SMIN = 0.3


def points(inst):
    return [[float(x), float(y)] for (x, y), s in zip(inst['xy'][:17], inst['scores'][:17]) if s >= SMIN]


def make(g, frame0, preds0, frames, keys, source):
    pair = T.click_pair(frame0, preds0)
    pts = {aid: (points(preds0[k]) if k is not None else []) for aid, k in pair.items()}
    return dict(group=g, pick_frame=keys[0], keyframes=keys, frames=frames, source=source, pick_instances=pair,
                prompts={aid: dict(pos=pts[aid], neg=pts['B' if aid == 'A' else 'A']) for aid in 'AB'},
                pick_boxes={aid: (preds0[k]['box_xyxy'] if k is not None else None) for aid, k in pair.items()})


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for sub in ('dev', 'harmony'): (OUT/sub).mkdir(parents=True, exist_ok=True)
    ann = e8.load_slot(BF.MERGED, 1)
    for dp in sorted(T.DENSE.glob('G*.json')):
        dd = json.loads(dp.read_text(encoding='utf-8')); g = dd['group']
        fr = {f['source_frame_index']: f for f in ann[g]['frames'] if f['review_status'] == 'complete'}
        pred = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((D/'eval_inference_v77/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        frames = sorted(f['frame'] for f in dd['frames']); keys = [k for k in dd['annotated'] if k in set(frames)]
        video = json.loads((D/'eval_keyframes_v79/packets'/g/'packet_v79.json').read_text(encoding='utf-8'))['video_path']
        doc = make(g, fr[keys[0]], pred[keys[0]], frames, keys, dict(kind='video', path=video))
        (OUT/'dev'/f'{g}.json').write_text(json.dumps(doc), encoding='utf-8'); print(g, len(frames), doc['pick_instances'])
    hann = e8.load_slot(HARM_ANN, 1)
    for pk in sorted(HARM_PK.iterdir()):
        g = pk.name; d = HARM_DENSE/g
        if not d.exists(): print(g, 'no dense frames yet'); continue
        fr = {f['source_frame_index']: f for f in hann[g]['frames']}
        pred = {f['source_frame_index']: f['people'] for f in e9.add_hips(json.loads((D/'eval_inference_h82/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))['frames']}
        keys = sorted(fr); frames = sorted(int(p.stem) for p in d.glob('*.jpg'))
        if not set(keys) <= set(frames): print(g, 'missing keyframes in dense'); continue
        doc = make(g, fr[keys[0]], pred[keys[0]], frames, keys, dict(kind='jpg_dir', path=str(d), scale=0.5))
        (OUT/'harmony'/f'{g}.json').write_text(json.dumps(doc), encoding='utf-8'); print(g, len(frames), doc['pick_instances'])


if __name__ == '__main__':
    main()
