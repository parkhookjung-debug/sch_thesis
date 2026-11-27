"""Prepare native RGB/missingness inputs and automatic proposals, no event GT."""
import argparse
import bisect
from collections import Counter
from pathlib import Path
import shutil
import cv2
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_video_v1 import checked,packet_id
from heel_hook_event_candidates_v2 import proposals,analysis_status


def prepare(root,output,protocol_path):
    if output.exists():raise ValueError('Use a new output; preserve previous research')
    protocol=read(protocol_path)
    for field in ('proximity_is_grip','grip_is_injury','referee_entry_is_tap','clinical_warning_enabled'):
        if protocol[field] is not False:raise ValueError('Unsafe event semantics')
    context=root/'data/derived/two_athlete/heel_setup_tonon_match_context_v1'
    packet=read(context/'packet.json');original=dict(packet);ident=original.pop('packet_id')
    if packet_id(original)!=ident or sha(context/'context.mp4')!=packet['context_sha256']:raise ValueError('Context changed')
    intake=root/'data/derived/two_athlete/early_sources_v1/aX0xVlO-MjU'
    timing=read(intake/'timestamps.json')
    if timing['sha256']!=packet['source_sha256']:raise ValueError('Source timing mismatch')
    previous=root/'data/derived/two_athlete/heel_setup_pair_expansion_v1'
    comparison=previous/'heel_setup_pair_comparison_v1'
    receipt=read(comparison/'receipt.json')
    if sha(comparison/'samples.json')!=receipt['artifacts']['samples.json']:raise ValueError('Cached comparison changed')
    samples=[r for r in read(comparison/'samples.json') if r['clip']=='tonon_reviewed']
    plan_dir=previous/'heel_setup_pair_tonon_positive_plan_v1'
    plan=read(plan_dir/'plan.json');pose_packet=read(plan_dir/'packet.json')
    pose_original=dict(pose_packet);pose_ident=pose_original.pop('packet_id')
    if packet_id(pose_original)!=pose_ident:raise ValueError('Pose packet changed')
    inference=previous/'tonon_reviewed_pair_inference_v1';infer_receipt=read(inference/'inference_receipt.json')
    if sha(plan_dir/'plan.json')!=infer_receipt['plan_sha256'] or plan['packet_id']!=pose_packet['packet_id']:
        raise ValueError('Pose plan mismatch')
    if pose_packet['source_sha256']!=packet['source_sha256'] or not len(samples)==len(plan['tasks'])==len(infer_receipt['cache']):raise ValueError('Source or plan mismatch')
    output.mkdir(parents=True);(output/'rgb_frames').mkdir();(output/'pose_cache').mkdir()
    shutil.copyfile(context/'context.mp4',output/'context.mp4')
    shutil.copyfile(context/'packet.json',output/'source_packet_snapshot.json')
    shutil.copyfile(protocol_path,output/'protocol_snapshot.json')
    pose_refs=[]
    for sample,task,ref in zip(samples,plan['tasks'],infer_receipt['cache']):
        cache=inference/'cache'/f"{task['key']}.json"
        if sample['task']!=task or ref['key']!=task['key'] or sha(cache)!=ref['sha256']:raise ValueError('Pose cache changed')
        data=read(cache)
        if data['task']!=task:raise ValueError('Pose cache task mismatch')
        valid=[checked(p)[1].tolist() for p in data['people']]
        shutil.copyfile(cache,output/'pose_cache'/cache.name)
        pose_refs.append(dict(key=task['key'],time_s=task['source_pts_s']-packet['source_start_s'],
             cache_sha256=sha(cache),raw_candidate_count=len(data['people']),observed_joint_masks=valid,
             pair_status=sample['variant']['status'],physical_identity_verified=False))
    pose_times=[r['time_s'] for r in pose_refs]
    first,last=packet['source_first_frame'],packet['source_last_frame']
    cap=cv2.VideoCapture(str(context/'context.mp4'));rows=[];prior=None
    try:
        for local,index in enumerate(range(first,last+1)):
            ok,bgr=cap.read()
            if not ok or bgr.shape!=(360,640,3):raise ValueError('Native context decode contract')
            pts=timing['frames'][index]['pts_s'];t=pts-packet['source_start_s']
            name=f'rgb_frames/{local:05d}.jpg';ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,88])
            if not ok:raise ValueError('RGB frame encode failed')
            jpeg.tofile(str(output/name))
            gray=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(160,90)).astype(float)
            motion=None if prior is None else float(np.abs(gray-prior).mean());prior=gray
            previous=bisect.bisect_right(pose_times,t+1e-8)-1
            available=(previous>=0 and pts<pose_packet['source_end_s'] and
                       0<=t-pose_times[previous]<=protocol['pose_cache_max_age_s']+1e-8)
            rows.append(dict(native_index=local,source_frame_index=index,source_pts_s=pts,time_s=t,
               rgb_file=name,rgb_sha256=sha(output/name),rgb_available=True,
               generic_rgb_change=motion,motion_is_tap=False,
               pose_reference=pose_refs[previous]['key'] if available else None,
               pose_age_s=t-pose_times[previous] if available else None,
               pair_status=pose_refs[previous]['pair_status'] if available else 'no_cached_pose',
               event_label=None))
        if cap.read()[0]:raise ValueError('Context contains unexpected extra native frames')
    finally:cap.release()
    windows=[]
    for start in range(0,len(rows)-31,8):
        indices=list(range(start,start+32))
        windows.append(dict(key=f'w_{start:05d}',native_indices=indices,
             source_start_s=rows[start]['source_pts_s'],source_end_s=timing['frames'][first+start+32]['pts_s'],
             time_start_s=rows[start]['time_s'],time_end_s=timing['frames'][first+start+32]['pts_s']-packet['source_start_s'],
             rgb_available=True,pose_missing_mask=[rows[i]['pose_reference'] is None for i in indices],
             event_labels=None,model_input_status='prepared_not_encoded_or_classified'))
    candidate=proposals(samples,pose_packet['duration_s'],protocol['candidate_max_gap_s'])
    for c in candidate:
        c['source_start_s']=packet['source_start_s']+c['start_s']
        c['source_end_s']=packet['source_start_s']+c['end_s']
    status=analysis_status(candidate,protocol)
    write(output/'rgb_index.json',rows);write(output/'pose_index.json',pose_refs)
    write(output/'windows.json',windows);write(output/'automatic_analysis.json',status)
    summary=dict(status='native_rgb_and_pose_inputs_prepared',duration_s=packet['duration_s'],
                 source_range=[packet['source_start_s'],packet['source_end_s']],native_rgb_frames=len(rows),
                 cached_pose_samples=len(pose_refs),frames_with_past_pose=sum(r['pose_reference'] is not None for r in rows),
                 frames_without_pose=sum(r['pose_reference'] is None for r in rows),windows=len(windows),
                 window_definition='32 native frames, hop 8; developmental input policy, not selected best model',
                 automatic_geometry_proposals=len(candidate),confirmed_events=0,user_frame_labels_requested=0,
                 new_model_calls=0,new_event_encoder_calls=0,training_steps=0,
                 semantic_event_detection_ready=False,event_accuracy=None,clinical_warning=None,
                 referee_context='finish includes referee; challenge/development only, not two-athlete primary evaluation',
                 permission=packet['permission'],training_eligible=False,held_out_test=False,
                 limitations=['Generic RGB change is not a tap detector','Cached skeleton ownership remains unverified',
                              'Missing RGB event heads, training permission and independent event references',
                              'No detector outputs fabricated from official match outcome or old setup reviews'])
    write(output/'summary.json',summary)
    (output/'code').mkdir()
    for name in ('heel_hook_event_prepare_v2.py','heel_hook_event_candidates_v2.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/'code'/name)
    files={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()}
    write(output/'receipt.json',dict(files=files,source_packet_id=packet['packet_id'],source_sha256=packet['source_sha256'],
         prior_pose_inference_receipt_sha256=sha(inference/'inference_receipt.json'),
         prior_comparison_receipt_sha256=sha(comparison/'receipt.json'),protocol_sha256=sha(protocol_path),
         code_hashes={n:sha(Path(__file__).with_name(n)) for n in ('heel_hook_event_prepare_v2.py','heel_hook_event_candidates_v2.py')},
         labels_created=0,clinical_claims=False))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--protocol',type=Path,default=Path(__file__).with_name('heel_hook_event_protocol_v2.json'))
    a=p.parse_args();prepare(a.root,a.output,a.protocol)
