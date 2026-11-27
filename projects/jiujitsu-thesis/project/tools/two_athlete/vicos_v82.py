"""v82: ViCoS BJJ live-sparring subset (CC BY-NC-SA 4.0; Hudovernik & Skočaj, MMSports'22) added as extra annotation groups.
Selection = data/external/vicos_bjj_v1/selection_v82/selection.json (position label + frame index only, seed 82, min gap 30).
Groups = one per sparring session: V01 session 00-02 (closed guard), V02 session 03-05 (50-50 + half guard), V03 session 06-08
(mount / side control). Only the 60 selected images are fetched from the official zip by HTTP range (no full download, no login).
ViCoS automatic poses are NOT copied into packets and never shown in the annotation UI.
Actions: fetch (.venv) | infer_onnx (.venv-topdown) | infer --model yolo|pmpose|vitpose|bmp (matching venv)."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path('D:/Assign/JIUJITSU')
sys.path.insert(0, str(ROOT/'tools/two_athlete'))
URL = 'https://data.vicos.si/datasets/JuiJuitsu/images.zip'
SEL = ROOT/'data/external/vicos_bjj_v1/selection_v82/selection.json'
RAW = ROOT/'data/external/vicos_bjj_v1/v82_images'
PACKETS = ROOT/'data/derived/two_athlete/eval_keyframes_v79/packets'
META_OLD = ROOT/'data/derived/two_athlete/segment_selection_v76/group_meta_v78.json'
META_NEW = ROOT/'data/derived/two_athlete/segment_selection_v76/group_meta_v82.json'
SESSIONS = {'V01': ('00', '01', '02'), 'V02': ('03', '04', '05'), 'V03': ('06', '07', '08')}
FPS = 30.0
CITATION = "Hudovernik V, Skočaj D. Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu. MMSports'22 (ACM MM workshop), 2022."


def sha(b): return hashlib.sha256(b).hexdigest()


def fetch():
    from PIL import Image
    from public_bjj_prepare import RangeFile
    from landmark_review_v79 import blank_review, validate_review
    picks = json.loads(SEL.read_text(encoding='utf-8'))['picks']
    RAW.mkdir(parents=True, exist_ok=True)
    remote = RangeFile(URL, budget=200 * 1024 * 1024)
    with zipfile.ZipFile(remote) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(('.jpg', '.png'))}
        for p in picks:
            t = RAW/(p['image'] + '.jpg')
            if not t.exists(): t.write_bytes(z.read(names[p['image']]))
    receipt = dict(url=URL, range_bytes=remote.transferred, archive_bytes=remote.size, etag=remote.etag, full_download=False,
                   files={p['image']: sha((RAW/(p['image'] + '.jpg')).read_bytes()) for p in picks},
                   license='CC BY-NC-SA 4.0', citation=CITATION, source_page='https://www.vicos.si/resources/jiujitsu/')
    (RAW/'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding='utf-8')
    meta = json.loads(META_OLD.read_text(encoding='utf-8'))
    meta['schema'] = 'group-meta-v82'
    for g, prefixes in SESSIONS.items():
        ps = sorted((p for p in picks if p['recording'] in prefixes), key=lambda p: (p['recording'], p['frame']))
        out = PACKETS/g; (out/'frames').mkdir(parents=True, exist_ok=True)
        images = []
        for p in ps:
            idx = int(p['image'])                     # unique image id (recording*100000 + frame)
            im = Image.open(RAW/(p['image'] + '.jpg')).convert('RGB'); path = out/'frames'/f'{idx:05d}.png'
            if not path.exists(): im.save(path)
            images.append(dict(source_frame_index=idx, decoded_pts_s=round(p['frame'] / FPS, 4), width=im.size[0], height=im.size[1],
                               sha256=sha(path.read_bytes()), vicos_image=p['image'], recording=p['recording'],
                               official_position=p['position'], selection_condition=p['condition']))
        manifest = dict(schema_version=2, source_sha256=sha(json.dumps([i['sha256'] for i in images]).encode()),
                        dataset_role='vicos_live_sparring_v82', source_group=g, video_path=None, license='CC BY-NC-SA 4.0',
                        citation=CITATION, selection='label/frame-index only, seed 82 (vicos_select_v82.py); ViCoS auto poses not included',
                        images=images)
        (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
        (out/'packet_v79.json').write_text(json.dumps(dict(video_path=None, second_annotator=False, external='vicos')), encoding='utf-8')
        review = blank_review(manifest); validate_review(review, manifest)
        for n in ('review_template.json', 'reviewer_1.json', 'reviewer_2.json'):
            (out/n).write_text(json.dumps(review, ensure_ascii=False), encoding='utf-8')
        meta['groups'][g] = dict(decision='include', condition='vicos_live_sparring', attire='see_frames', activity='live',
                                 activity_detail='positional_sparring', camera='fixed_or_steady', flag_background_people=False,
                                 flag_referee=False, flag_text_overlay=False, flag_handheld=True, flag_small_subjects=False,
                                 note='ViCoS session; per-frame official position in manifest; three smartphone cameras')
        print(dict(group=g, frames=len(images)), flush=True)
    META_NEW.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print(dict(range_bytes=remote.transferred))


def infer_onnx():
    import harmony_external_v82 as h
    h.PACKETS = PACKETS; h.PRED = ROOT/'data/derived/two_athlete/eval_inference_v77'
    h.infer_onnx()        # skips groups that already have outputs


def infer(model):
    import harmony_external_v82 as h
    h.PACKETS = PACKETS
    h.PRED = ROOT/'data/derived/two_athlete/eval_inference_v77' if model == 'yolo' else ROOT/'data/derived/two_athlete/eval_inference_v80'
    if model != 'yolo':   # pmpose/vitpose read RTMO boxes from v77 rtmo_l
        mod = {'pmpose': 'eval_infer_v80', 'vitpose': 'eval_infer_v80_vitpose', 'bmp': 'eval_infer_v80_bmp'}[model]
        m = __import__(mod); m.PACKETS = PACKETS
        if hasattr(m, 'BOXES'): m.BOXES = ROOT/'data/derived/two_athlete/eval_inference_v77/rtmo_l'
        m.main(0) if model == 'bmp' else m.main()
        return
    h.infer('yolo')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('action'); a.add_argument('--model')
    x = a.parse_args()
    {'fetch': fetch, 'infer_onnx': infer_onnx}.get(x.action, lambda: infer(x.model))()
