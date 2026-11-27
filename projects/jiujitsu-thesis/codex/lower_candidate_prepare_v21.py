"""Raw-only source screening precedes fixed model proposals and training review."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_review_v21 import packet_id

ROOT = Path('D:/Assign/JIUJITSU')
BASE = ROOT/'data/derived/two_athlete'
SELECTED = ('S46WqRwc9v4',)
SAMPLES = (1, 2, 3, 4, 5, 6)


def prepare(phase):
    target = phase/'packet'; target.mkdir(exist_ok=True)
    frames = []; protected = {}
    for ident in SELECTED:
        source = phase/'intake'/ident/'source.mp4'
        screen = phase/'screen'/ident
        receipt = read(screen/'receipt.json')
        if sha(source) != receipt['source_sha256']:
            raise ValueError('Source changed')
        protected[str(source.resolve())] = sha(source)
        for n in SAMPLES:
            r = receipt['rows'][n-1]; key = ident+f'_s{n}'
            image = screen/r['file']; dest = target/'frames'/(key+'.png')
            dest.parent.mkdir(exist_ok=True)
            if sha(image) != r['image_sha256']:
                raise ValueError('Screen frame changed')
            if not dest.exists():
                shutil.copy2(image, dest)
            if sha(dest) != sha(image):
                raise ValueError('Copy changed')
            start = max(0, r['source_time_s']-4)
            frames.append(dict(key=key, case=ident, width=640, height=360, source_time_s=r['source_time_s'],
                source_native_index=r['native_index'], image_sha256=sha(dest),
                image=str(dest.resolve()), source=str(source.resolve()), context_start_s=start,
                context_time_s=r['source_time_s']-start))
    write(phase/'pre_inference_plan.json', dict(schema='lower-candidate-plan-v21', frames=frames,
        selected_sources=list(SELECTED), raw_screen_samples=list(SAMPLES), frame_selection='fixed duration fractions before any model outputs',
        developer_scene_observation='two visible demonstrators on selected raw samples; clip continuity still needs reviewer confirmation',
        excluded=dict(**{'8ViMX5iXaGY':'third person in background; vertical low-resolution source',
                          'N5vRY54EQFg':'class audience and other training pairs',
                          'zQ-FNH5a01k':'third seated observer and a standing third body; not two-only'}),
        reserved=dict(video_id='aHQozQc-feU', mode='metadata_only', optimizer_approved=False,
            independent_test=False, reason='known athlete overlaps prior development; two-only scene not verified'),
        protected=protected, human_answers=0, training_steps=0, independent_test=False,
        purpose='training_development_not_evaluation', model_approval=None,
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('lower_candidate_prepare_v21.py','lower_candidate_review_v21.py')}))


def infer(phase):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from environment_pose_probe import RTMO_SHA, verify_vendor
    from rtmo_probe import decode, VENDOR_COMMIT
    from wholebody_rotation_probe import MODEL_HASH
    from upper_duplicate_v1 import suppress
    prepare(phase)
    plan = read(phase/'pre_inference_plan.json')
    for p,h in plan['protected'].items():
        if sha(Path(p)) != h:
            raise ValueError('Frozen source changed')
    vendor = BASE/'vendor/rtmlib'; verify_vendor(vendor, VENDOR_COMMIT)
    sys.path.insert(0, str(vendor))
    from rtmlib import RTMO, RTMPose
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    models = dict(rtmo=BASE/'models/rtmo_l_body7_640/end2end.onnx', rtmw=BASE/'models/rtmw_dw_x_l_384x288/end2end.onnx')
    if sha(models['rtmo']) != RTMO_SHA or sha(models['rtmw']) != MODEL_HASH:
        raise ValueError('Official model changed')
    write(phase/'inference_plan.json', dict(pre_inference_sha256=sha(phase/'pre_inference_plan.json'),
        model_sha256={k:sha(v) for k,v in models.items()}, vendor_commit=VENDOR_COMMIT,
        proposal_rule='RTMW knees/ankles plus <=4 same-kind RTMO disagreements >8px; no confidence-calibrated GT',
        additional_points='two fixed image locations, unlabeled; NOT automatic negatives', force_two=False,
        human_prompt=False, training_steps=0, code_sha256=sha(Path(__file__))))
    opt = ort.SessionOptions(); opt.intra_op_num_threads=4; opt.inter_op_num_threads=1; opt.log_severity_level=3
    detector = pose = None; new_detector = new_pose = 0
    packet_frames = []; media = {}; cache = phase/'inference'; cache.mkdir(exist_ok=True)
    for f in plan['frames']:
        path = cache/(f['key']+'.json')
        if not path.exists():
            if detector is None:
                detector = RTMO(str(models['rtmo']), model_input_size=(640,640), backend='onnxruntime', device='cpu')
                detector.session = ort.InferenceSession(str(models['rtmo']), sess_options=opt, providers=['CPUExecutionProvider'])
                pose = RTMPose(str(models['rtmw']), model_input_size=(288,384), to_openpose=False, backend='onnxruntime', device='cpu')
                pose.session = ort.InferenceSession(str(models['rtmw']), sess_options=opt, providers=['CPUExecutionProvider'])
            bgr = cv2.imdecode(np.fromfile(f['image'], np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape!=(360,640,3) or sha(Path(f['image'])) != f['image_sha256']:
                raise ValueError('Current raw image changed')
            inp,ratio = detector.preprocess(bgr)
            raw = decode(detector.inference(inp), ratio, [0,0], multiclass_nms); new_detector+=1
            people = [dict(xy=p['raw_xy'], scores=p['raw_keypoint_scores'],box_xyxy=p['box_xyxy'],detector_score=p['detection_score']) for p in raw]
            kept = suppress(people)['candidates']; whole = []
            if 1<=len(kept)<=2:
                boxes = [[max(0.,p['box_xyxy'][0]),max(0.,p['box_xyxy'][1]),min(640.,p['box_xyxy'][2]),min(360.,p['box_xyxy'][3])] for p in kept]
                if any(b[0]>=b[2] or b[1]>=b[3] for b in boxes):
                    raise ValueError('Invalid automatic box')
                xy,scores = pose(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB), bboxes=boxes); new_pose+=len(boxes)
                whole = [dict(xy=x.tolist(),scores=s.tolist()) for x,s in zip(xy,scores)]
            write(path, dict(frame=f, plan_sha256=sha(phase/'inference_plan.json'), raw_people=people,
                retained_people=kept, wholebody=whole, rtmo_calls=1, rtmw_person_crops=len(whole), training_steps=0))
        result = read(path)
        if result['frame']!=f or result['plan_sha256']!=sha(phase/'inference_plan.json'):
            raise ValueError('Cache contract changed')
        proposals = []
        def add(person, model, index, disagreement=False):
            for j,kind in ((13,'knee'),(14,'knee'),(15,'ankle'),(16,'ankle')):
                xy=person['xy'][j]; score=person['scores'][j]
                if not (np.isfinite(xy).all() and np.isfinite(score) and score>0 and 0<=xy[0]<640 and 0<=xy[1]<360):
                    continue
                if disagreement and (sum(p['model']=='RTMO' for p in proposals)>=4 or any(p['suggested_kind']==kind and np.linalg.norm(np.asarray(p['xy'])-xy)<=8 for p in proposals)):
                    continue
                proposals.append(dict(id=f'{model.lower()}_{index}_{j}', model=model, xy=xy,
                    suggested_kind=kind, model_slot=index, owner=None, raw_response=score, label_source='unreviewed_model_proposal'))
        for i,p in enumerate(result['wholebody']):
            add(p,'RTMW',i)
        for i,p in enumerate(result['retained_people']):
            add(p,'RTMO',i, bool(result['wholebody']))
        for i,xy in enumerate(([64.,36.],[576.,324.])):
            proposals.append(dict(id='spatial_'+str(i),model='scheduled_point',xy=xy,suggested_kind=None,
                model_slot=None,owner=None,raw_response=None,label_source='unreviewed_spatial_probe_not_negative'))
        video = phase/'packet/media'/(f['key']+'.mp4'); video.parent.mkdir(exist_ok=True)
        if not video.exists():
            cmd = [str(ROOT/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-n','-ss',str(f['context_start_s']),'-i',f['source'],
                '-t','8','-an','-vf','scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2',
                '-c:v','libx264','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
            p = subprocess.run(cmd,capture_output=True,timeout=90)
            if p.returncode:
                raise ValueError(p.stderr.decode('utf-8',errors='replace')[-500:])
        media[f['key']]=dict(video='media/'+video.name,sha256=sha(video))
        packet_frames.append({k:v for k,v in f.items() if k not in ('image','source','context_start_s')}|dict(proposals=proposals))
        print(dict(frame=f['key'],proposals=len(proposals),rtmo_people=len(result['retained_people'])),flush=True)
    packet = dict(schema='lower-candidate-packet-v21', purpose='training_development_not_evaluation',
        frames=packet_frames,media=media,independent_test=False,model_assisted=True,optimizer_approved=False,
        scene_verified_by_expert=False, anatomical_sides=False, training_rights_verified=False,
        original_sources={s:read(phase/'intake'/s/'metadata.json') for s in SELECTED})
    packet['packet_id']=packet_id(packet);write(phase/'packet/packet.json',packet)
    write(phase/'preparation_receipt.json',dict(frames=len(packet_frames),sources=len(SELECTED),
        proposals=sum(len(f['proposals']) for f in packet_frames), rtmo_calls=len(packet_frames),
        rtmw_person_crops=sum(read(p)['rtmw_person_crops'] for p in cache.glob('*.json')),
        human_labels=0,training_steps=0,independent_accuracy=None,packet_sha256=sha(phase/'packet/packet.json')))
    print(dict(new_rtmo_calls=new_detector,new_rtmw_person_crops=new_pose,human_labels=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args(); prepare(a.phase) if a.prepare_only else infer(a.phase)
