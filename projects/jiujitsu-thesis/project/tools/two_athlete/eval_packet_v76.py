"""v76 evaluation packets (review_app landmark format, no model overlay) and separate RTMO->RTMW AI drafts."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from heel_setup_geometry_probe_v1 import sha, write
from landmark_review import blank_landmark_frame

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
SEL = BASE/'segment_selection_v76'
KEY = BASE/'eval_keyframes_v76'


def chosen():
    prop = json.loads((SEL/'proposals.json').read_text(encoding='utf-8'))
    rows = {r['video_id']: r for r in prop['rows']}
    screen = json.loads((SEL/'visual_screen_v76.json').read_text(encoding='utf-8'))
    return [(c, rows[c['video_id']], dict(start_s=c['start_s'], end_s=c['end_s']))
            for c in screen['groups'] if c['decision'] == 'include']


def packets():
    from PIL import Image
    for c, r, s in chosen():
        g = c['source_group']; src = KEY/'frames'/g/c['segment_id']; out = KEY/'packets'/g
        if (out/'manifest.json').exists(): continue
        (out/'frames').mkdir(parents=True, exist_ok=True)
        images = []
        for p in sorted(src.glob('*.png')):
            shutil.copy2(p, out/'frames'/p.name)
            idx = int(p.stem); w, h = Image.open(p).size
            images.append(dict(source_frame_index=idx, decoded_pts_s=round(idx/r['native_fps'], 4), width=w, height=h, sha256=sha(out/'frames'/p.name)))
        manifest = dict(schema_version=2, source_sha256=r['source_sha256'], dataset_role='evaluation_v76_all_groups_test',
            research_permission='CC license signal at download; original rights/attribution audit pending',
            model_annotations_included=False,
            selection=f"{len(images)} evenly spaced keyframes in automatic segment {c['segment_id']} ({s['start_s']}-{s['end_s']} s); not hand-picked",
            source_group=g, segment_id=c['segment_id'], video_id=r['video_id'], source_url='https://www.youtube.com/watch?v='+r['video_id'],
            channel=r['channel'], license=r['license'], condition=c['condition'], heel_hook_seen_in_screen=c.get('heel_hook_seen', False),
            protocol='docs/eval_protocol_v76.md', video_path=r['path'], images=images)
        write(out/'manifest.json', manifest)
        review = dict(schema_version=2, source_sha256=r['source_sha256'], dataset_role=manifest['dataset_role'], reviewer_id=None,
                      not_ground_truth=True, status='pending_independent_human_annotation',
                      frames=[blank_landmark_frame(i) for i in images])
        for name in ('review_template.json', 'reviewer_1.json', 'reviewer_2.json'): write(out/name, review)
        print(dict(packet=g, frames=len(images)), flush=True)


def drafts():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import RTMO_SHA, verify_vendor
    from rtmo_probe import decode, VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    from upper_duplicate_v1 import suppress
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT); sys.path.insert(0, str(vendor))
    from rtmlib import RTMO, RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    models = dict(rtmo=BASE/'models/rtmo_l_body7_640/end2end.onnx', rtmw=BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx')
    if sha(models['rtmo']) != RTMO_SHA or sha(models['rtmw']) != MODEL_HASH: raise ValueError('Frozen official model mismatch')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 6; opt.log_severity_level = 3
    det = RTMO(str(models['rtmo']), model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    det.session = ort.InferenceSession(str(models['rtmo']), sess_options=opt, providers=['CPUExecutionProvider'])
    pose = RTMPose(str(models['rtmw']), model_input_size=(288, 384), to_openpose=False, backend='onnxruntime', device='cpu')
    pose.session = ort.InferenceSession(str(models['rtmw']), sess_options=opt, providers=['CPUExecutionProvider'])
    (KEY/'ai_draft_rtmw').mkdir(parents=True, exist_ok=True)
    for c, r, s in chosen():
        g = c['source_group']; target = KEY/'ai_draft_rtmw'/(g+'.json')
        if target.exists(): continue
        manifest = json.loads((KEY/'packets'/g/'manifest.json').read_text(encoding='utf-8')); frames = []
        for im in manifest['images']:
            p = KEY/'packets'/g/'frames'/f"{im['source_frame_index']:05d}.png"
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR); H, W = bgr.shape[:2]
            inp, ratio = det.preprocess(bgr)
            raw = decode(det.inference(inp), ratio, [0, 0], multiclass_nms)
            people = [dict(xy=q['raw_xy'], scores=q['raw_keypoint_scores'], box_xyxy=q['box_xyxy'], detector_score=q['detection_score']) for q in raw]
            kept = suppress(people)['candidates'] if people else []
            whole = []
            if kept:
                boxes = [[max(0., q['box_xyxy'][0]), max(0., q['box_xyxy'][1]), min(W, q['box_xyxy'][2]), min(H, q['box_xyxy'][3])] for q in kept]
                xy, sc = pose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=boxes)
                whole = [dict(box_xyxy=b, detector_score=q['detector_score'], wholebody_xy=x.tolist(), wholebody_scores=v.tolist())
                         for b, q, x, v in zip(boxes, kept, xy, sc)]
            frames.append(dict(source_frame_index=im['source_frame_index'], image_sha256=im['sha256'], rtmo_people=len(people),
                               retained_people=len(kept), people=whole))
        write(target, dict(schema='eval-ai-draft-rtmw-v76', source_group=g, packet_manifest_sha256=sha(KEY/'packets'/g/'manifest.json'),
            models=dict(rtmo=RTMO_SHA, rtmw=MODEL_HASH), rule='RTMO-L boxes after duplicate suppression -> RTMW-x wholebody per box; no GT boxes, no forcing two',
            keypoint_index='COCO-WholeBody 133 (knees 13/14, ankles 15/16)', not_ground_truth=True, for_eval_view=False, frames=frames))
        print(dict(draft=g, frames=len(frames), people=[f['retained_people'] for f in frames]), flush=True)


def previews():
    """AI-draft overlay previews for the optional correction track (never used as final-eval view)."""
    from PIL import Image, ImageDraw
    (KEY/'ai_draft_preview').mkdir(exist_ok=True)
    for c, r, s in chosen():
        g = c['source_group']; d = json.loads((KEY/'ai_draft_rtmw'/(g+'.json')).read_text(encoding='utf-8'))
        tiles = []
        for f in d['frames']:
            im = Image.open(KEY/'packets'/g/'frames'/f"{f['source_frame_index']:05d}.png").convert('RGB'); dr = ImageDraw.Draw(im)
            for k, p in enumerate(f['people']):
                col = ['red', 'cyan', 'yellow', 'lime'][k % 4]; dr.rectangle(p['box_xyxy'], outline=col, width=2)
                xy, sc = p['wholebody_xy'], p['wholebody_scores']
                for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):
                    if sc[a] > .3 and sc[b] > .3: dr.line([tuple(xy[a]), tuple(xy[b])], fill=col, width=3)
                for j in (13, 14, 15, 16):
                    if sc[j] > .3: dr.ellipse([xy[j][0]-5, xy[j][1]-5, xy[j][0]+5, xy[j][1]+5], outline=col, width=2)
            tiles.append(im.resize((384, int(im.height*384/im.width))))
        w, h = tiles[0].size; canvas = Image.new('RGB', (w*5, h*2), 'white')
        for i, t in enumerate(tiles): canvas.paste(t, ((i % 5)*w, (i//5)*h))
        canvas.save(KEY/'ai_draft_preview'/f'{g}.jpg')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--action', choices=('packets', 'drafts', 'previews'), required=True)
    {'packets': packets, 'drafts': drafts, 'previews': previews}[a.parse_args().action]()
