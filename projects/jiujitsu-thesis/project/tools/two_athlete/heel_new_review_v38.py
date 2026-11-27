"""Native new-video review with weak model proposals and separate human storage."""
import argparse
import bisect
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from heel_binary_core_v36 import features_for_arms,window_schedule,prediction_intervals
from heel_balanced_repeat_v37 import fit
from heel_hook_rgb_probe_v1 import save_array
from heel_semantic_v34 import packet_id,blank,validate
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked

SETTINGS=dict(schema='heel-new-review-protocol-v38',seed=2701,proposal_arm='temporal_mean',
    threshold=.5,threshold_role='uncalibrated editable proposal, never clinical warning',
    human_truth_created=False,new_video_supervised_training=False,
    title_used_as_label=False,primary_domain='BJJ',auxiliary_domain='Sambo grappling foot control')


def drafts_from_model(units,predictions,duration):
    rows=prediction_intervals(units,predictions,duration)
    drafts=[]
    for i,row in enumerate(rows):
        label='heel_control_visible' if row['label']=='heel_control_visible' else 'unreviewed'
        drafts.append(dict(id='model_'+str(i),start_s=row['start_s'],end_s=row['end_s'],
            suggested_label=label,verified=False,provenance='current_balanced_binary_model_uncalibrated_not_human_truth'))
    return drafts


def prepare(root,out):
    sys.path.insert(0,str(root))
    from bjj_pilot.media import extract_timestamps
    from youtube_event_decode_v2 import decode
    cycle=root/'data/derived/two_athlete/heel_youtube_cycle_v37'
    decisions=read(cycle/'next_candidates.json')['decisions']
    if (out/'data_plan.json').exists():raise ValueError('Prepared plan already exists')
    target=out/'packet';(target/'media').mkdir(parents=True);(target/'frames').mkdir()
    clips=[];frames=[];units=[];media={};posters=[];sources=[];protected={}
    protected[str(cycle/'next_candidates.json')]=sha(cycle/'next_candidates.json')
    for decision in decisions:
        if not decision['continuous_candidate_ranges']:continue
        vid=decision['video_id']
        location='heel_youtube_intake_v37' if vid=='DoPxa1Qp-tY' else 'heel_youtube_intake_extra_v37'
        folder=cycle/location/vid;source=folder/'source.mp4';receipt=read(folder/'receipt.json');meta=read(folder/'metadata.json')
        if sha(source)!=receipt['source_sha256'] or sha(folder/'metadata.json')!=receipt['metadata_sha256']:
            raise ValueError('Original new intake differs')
        timing=read(folder/'timestamps.json')
        if timing['sha256']!=sha(source):raise ValueError('Native clock identity differs')
        for p in (source,folder/'metadata.json',folder/'receipt.json',folder/'timestamps.json'):protected[str(p)]=sha(p)
        times=[r['source_local_s'] for r in timing['frames']]
        domain='BJJ' if decision['role']=='BJJ_development_review_candidate' else 'Sambo_auxiliary'
        for ordinal,(start,end) in enumerate(decision['continuous_candidate_ranges'],1):
            ident=('bjj' if domain=='BJJ' else 'aux')+str(ordinal)
            a=bisect.bisect_left(times,start-1e-8);b=bisect.bisect_left(times,end-1e-8)
            if not 0<=a<b<len(times):raise ValueError('Review range outside source')
            actual_start,actual_end=times[a],times[b];duration=actual_end-actual_start;local=[t-actual_start for t in times[a:b]]
            video=target/'media'/(ident+'.mp4')
            filters=f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2'
            result=subprocess.run([str(root/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-threads','2','-i',str(source),
                '-vf',filters,'-an','-fps_mode','passthrough','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',
                '-movflags','+faststart','-n',str(video)],capture_output=True,timeout=180)
            if result.returncode:raise ValueError('Review encoding failed: '+result.stderr.decode(errors='replace')[-500:])
            encoded=extract_timestamps(video,str(root/'tools/ffmpeg/bin/ffprobe.exe'))
            if encoded['status']!='ok' or len(encoded['frames'])!=len(local):raise ValueError('Review frame count differs')
            max_error=max(abs(t-f['source_local_s']) for t,f in zip(local,encoded['frames']))
            if max_error>.002:raise ValueError('Review clock drift')
            windows=window_schedule(local,duration);wanted=sorted({a+i for w in windows for i in w['native_indices']})
            pixels=decode(source,wanted);tokens={};rgb=out/'rgb_frames'/ident;rgb.mkdir(parents=True)
            for index in wanted:
                path=rgb/(str(index)+'.png');Image.fromarray(pixels[index]).save(path);tokens[index]=len(frames)
                frames.append(dict(clip=ident,native_index=index-a,source_frame_index=index,source_local_s=times[index],
                    image=str(path.resolve()),image_sha256=sha(path)))
            for window in windows:
                selected=[tokens[a+i] for i in window['native_indices']]
                units.append(dict(key=ident+'_'+window['key'],clip=ident,source_group=decision['source_group'],
                    start_s=window['start_s'],end_s=window['end_s'],frame_rows=selected,center_frame_row=selected[8],
                    reference_time_s=local[window['native_indices'][8]]))
            poster=target/'frames'/(ident+'.png');Image.fromarray(pixels[wanted[len(wanted)//2]]).save(poster)
            clips.append(dict(id=ident,display_name=('주짓수 ' if domain=='BJJ' else '대조(삼보) ')+str(ordinal),
                duration_s=duration,frame_times_s=local,draft_segments=[]))
            posters.append(dict(key=ident,image_sha256=sha(poster)));media[ident]=dict(video='media/'+ident+'.mp4',sha256=sha(video))
            sources.append(dict(id=ident,video_id=vid,source_url=meta['webpage_url'],author=meta['channel'],domain=domain,
                source_group=decision['source_group'],source_group_reason=decision['group_reason'],
                source_sha256=sha(source),source_range=[actual_start,actual_end],maximum_pts_error_s=max_error,
                human_truth=False,independent_test=False,source_role='development_review_pending'))
            print(dict(prepared_clip=ident,seconds=duration),flush=True)
    baseline=root/'data/derived/two_athlete/heel_binary_comparison_v36'
    for name in ('resnet18-f37072fd.pth','receipt.json'):copy_checked(baseline/'model'/name,out/'model'/name)
    for p in (baseline/'frame_features.npy',baseline/'targets.npy',baseline/'units.json',baseline/'human_snapshot.json'):
        protected[str(p)]=sha(p)
    write(out/'protocol.json',SETTINGS);write(out/'units.json',units)
    write(out/'packet_draft.json',dict(clips=clips,frames=posters,media=media,
        taxonomy=read(root/'data/derived/two_athlete/heel_semantic_v34/packet/packet.json')['taxonomy']))
    write(out/'sources.json',sources)
    write(out/'data_plan.json',dict(schema='heel-new-review-frame-plan-v38',frames=frames,
        model_path='model/resnet18-f37072fd.pth',model_sha256=sha(out/'model/resnet18-f37072fd.pth'),
        protected=protected,code_sha256=sha(Path(__file__)),baseline=str(baseline),
        binary_core_sha256=sha(Path(__file__).with_name('heel_binary_core_v36.py')),
        balanced_core_sha256=sha(Path(__file__).with_name('heel_balanced_repeat_v37.py'))))


def propose(out):
    plan=read(out/'data_plan.json')
    if sha(Path(__file__))!=plan['code_sha256'] or sha(Path(__file__).with_name('heel_balanced_repeat_v37.py'))!=plan['balanced_core_sha256']:
        raise ValueError('Prepared proposal code changed')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Human/source inputs changed')
    units=read(out/'units.json');new_x=features_for_arms(np.load(out/'frame_features.npy',allow_pickle=False),units)['temporal_mean']
    base=Path(plan['baseline']);old_units=read(base/'units.json')
    old_x=features_for_arms(np.load(base/'frame_features.npy',allow_pickle=False),old_units)['temporal_mean']
    y=np.load(base/'targets.npy',allow_pickle=False)
    job=out/'proposal_head';job.mkdir(exist_ok=True)
    if (job/'receipt.json').exists():
        record=read(job/'receipt.json')
        if any(sha(job/n)!=h for n,h in record['arrays'].items()):raise ValueError('Proposal checkpoint changed')
        predictions=np.load(job/'predictions.npy',allow_pickle=False)
    else:
        fitted=fit(old_x[y>=0],y[y>=0],new_x,SETTINGS['seed'])
        arrays={n:fitted[n[:-4]] for n in ('weight.npy','bias.npy','logits.npy','predictions.npy')}
        for name,array in arrays.items():save_array(job/name,array)
        write(job/'receipt.json',dict(arrays={n:sha(job/n) for n in arrays},optimizer_steps=fitted['steps'],
            train_centers=int((y>=0).sum()),training_source='existing v34 human truth only, no new video truth',
            purpose='editable draft generation, not independent test',independent_test=False,calibrated=False,
            baseline_input_hashes={n:sha(base/n) for n in ('frame_features.npy','targets.npy','units.json','human_snapshot.json')},
            initial_sha256=fitted['initial_sha256'],train_class_weights=fitted['train_class_weights']))
        predictions=fitted['predictions']
    draft=read(out/'packet_draft.json')
    for clip in draft['clips']:
        selected=[i for i,u in enumerate(units) if u['clip']==clip['id']]
        clip['draft_segments']=drafts_from_model([units[i] for i in selected],predictions[selected],clip['duration_s'])
    packet=dict(draft,schema='heel-semantic-packet-v34',purpose='development_annotation_not_independent_evaluation',
        model_assisted=True,independent_test=False,optimizer_approved=False,
        source_domains_separate=True,proposal_model=SETTINGS)
    packet['packet_id']=packet_id(packet)
    validate(blank(packet,'1'),packet,'1',False);write(out/'packet/packet.json',packet)
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Old input changed')
    write(out/'preparation_receipt.json',dict(packet_sha256=sha(out/'packet/packet.json'),sources_sha256=sha(out/'sources.json'),
        feature_sha256=sha(out/'frame_features.npy'),proposal_receipt_sha256=sha(job/'receipt.json'),
        clips=len(packet['clips']),seconds=sum(c['duration_s'] for c in packet['clips']),
        proposed_segments=sum(len(c['draft_segments']) for c in packet['clips']),
        suggested_positive_segments=sum(s['suggested_label']=='heel_control_visible' for c in packet['clips'] for s in c['draft_segments']),
        human_confirmed_segments=0,proposal_optimizer_steps=100,new_video_supervised_steps=0,
        independent_test=False,clinical_results=None))
    print(read(out/'preparation_receipt.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('prepare','propose'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.root,a.output) if a.action=='prepare' else propose(a.output)
