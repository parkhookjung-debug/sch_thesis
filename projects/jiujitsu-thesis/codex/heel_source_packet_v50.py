"""Five-source short review candidates with frozen editable proposals, no truth."""
import argparse
import bisect
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from heel_binary_core_v36 import features_for_arms, window_schedule
from heel_contrast_center_fix_v41 import unique_centers
from heel_semantic_v34 import blank, validate, packet_id
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array
from small_expert_review_install_v1 import copy_checked

RANGES = [
    ('new01a','otCtiQDiP1c',20.,32.),('new01b','otCtiQDiP1c',146.,158.),
    ('new02a','Yg3-k-tEaxI',34.,46.),('new02b','Yg3-k-tEaxI',96.,108.),
    ('new03a','xnsPymfgZu4',16.,28.),('new03b','xnsPymfgZu4',56.,68.),
    ('new04a','EQxraY_GIkQ',58.,70.),('new04b','EQxraY_GIkQ',92.,104.),
    ('new05a','EfBYDWe4SRE',120.,132.),('new05b','EfBYDWe4SRE',144.,156.)]


def clip_bounds(times,start,end):
    t=np.asarray(times,float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not 0<=start<end:
        raise ValueError('Strictly increasing native time and positive range required')
    a=bisect.bisect_left(times,start-1e-8); b=bisect.bisect_left(times,end-1e-8)
    if not 0<=a<b<len(times):raise ValueError('Range outside native clock')
    return a,b


def block_drafts(units,predictions,duration):
    p=np.asarray(predictions); times=np.asarray([u['reference_time_s'] for u in units])
    if p.shape!=times.shape or not np.isin(p,[0,1]).all() or not duration>0 or len(np.unique(times))!=len(times):
        raise ValueError('Unique matched binary centers required')
    count=int(np.ceil(duration/4.));edges=np.linspace(0,duration,count+1); result=[]
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        mask=(times>=a)&(times<b); votes=p[mask]
        positive=bool(len(votes) and votes.mean()>.5)
        result.append(dict(id='draft_'+str(i),start_s=float(a),end_s=float(b),
            suggested_label='heel_control_visible' if positive else 'unreviewed', verified=False,
            provenance='frozen v43 three-head mean-logit proposal; fixed <=4s blocks; NOT human truth',
            positive_center_votes=int(votes.sum()),center_votes=len(votes),
            negative_is_not_specific_semantic_label=True))
    return result


def prepare(root,out,screen):
    sys.path.insert(0,str(root));from bjj_pilot.media import extract_timestamps
    from youtube_event_decode_v2 import decode
    inventory=read(screen/'receipt.json');mapping={r['video_id']:r for r in inventory['sources']}
    protected=dict(inventory['protected']);protected[str(screen/'receipt.json')]=sha(screen/'receipt.json')
    target=out/'packet';(target/'media').mkdir(parents=True,exist_ok=True);(target/'frames').mkdir(exist_ok=True)
    clips=[];frames=[];units=[];sources=[];media={};posters=[]
    for ordinal,(ident,vid,start,end) in enumerate(RANGES):
        entry=mapping[vid];source=Path(entry['local_source']);timing=read(Path(entry['native_clock']))
        if sha(source)!=timing['sha256']:raise ValueError('Source/clock mismatch')
        times=[r['source_local_s'] for r in timing['frames']];a,b=clip_bounds(times,start,end)
        local=[t-times[a] for t in times[a:b]];duration=times[b]-times[a]
        video=target/'media'/(ident+'.mp4');clockpath=out/(ident+'_encoded_clock.json')
        if not video.exists():
            filters=f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2'
            r=subprocess.run([str(root/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-threads','2','-i',str(source),
                '-vf',filters,'-an','-fps_mode','passthrough','-c:v','libx264','-preset','fast','-crf','18',
                '-pix_fmt','yuv420p','-movflags','+faststart','-n',str(video)],capture_output=True,timeout=180)
            if r.returncode:raise ValueError('Candidate encoding failed: '+r.stderr.decode(errors='replace')[-500:])
        if not clockpath.exists():
            encoded=extract_timestamps(video,str(root/'tools/ffmpeg/bin/ffprobe.exe'));encoded.pop('path',None)
            write(clockpath,encoded)
        encoded=read(clockpath)
        if encoded['status']!='ok' or encoded['sha256']!=sha(video) or len(encoded['frames'])!=len(local):raise ValueError('Clip frame identity differs')
        error=max(abs(t-r['source_local_s']) for t,r in zip(local,encoded['frames']))
        if error>.002:raise ValueError('Native clip clock drift')
        windows=window_schedule(local,duration);wanted=sorted({a+i for w in windows for i in w['native_indices']})
        pixels=decode(source,wanted);tokens={};rgb=out/'rgb_frames'/ident;rgb.mkdir(parents=True,exist_ok=True)
        for index in wanted:
            path=rgb/(str(index)+'.png');picture=Image.fromarray(pixels[index])
            if path.exists():
                with Image.open(path) as prior:
                    if not np.array_equal(np.asarray(prior),np.asarray(picture)):raise ValueError('RGB changed')
            else:picture.save(path)
            tokens[index]=len(frames);frames.append(dict(clip=ident,native_index=index-a,source_frame_index=index,
                source_local_s=times[index],image=str(path.resolve()),image_sha256=sha(path)))
        group='v50_'+vid+'_publisher_session_pending'
        raw=[]
        for w in windows:
            rows=[tokens[a+i] for i in w['native_indices']]
            raw.append(dict(key=ident+'_'+w['key'],clip=ident,source_group=group,start_s=w['start_s'],end_s=w['end_s'],
                frame_rows=rows,center_frame_row=rows[8],reference_time_s=local[w['native_indices'][8]]))
        clean,_,_=unique_centers(raw,np.zeros(len(raw),np.int64));units.extend(clean)
        poster=target/'frames'/(ident+'.png');picture=Image.fromarray(pixels[wanted[len(wanted)//2]])
        if not poster.exists():picture.save(poster)
        clips.append(dict(id=ident,display_name=f'새 원본 {ordinal//2+1} · {"A" if ordinal%2==0 else "B"}',
            duration_s=duration,frame_times_s=local,draft_segments=[]))
        posters.append(dict(key=ident,image_sha256=sha(poster)));media[ident]=dict(video='media/'+ident+'.mp4',sha256=sha(video))
        sources.append(dict(id=ident,video_id=vid,source_url=entry['source_url'],author=entry['channel'],
            source_sha256=sha(source),source_range=[times[a],times[b]],source_frame_range=[a,b],
            source_group=group,source_group_status='provisional; original athlete/gym/session/reupload audit pending',
            domain='BJJ_candidate_unconfirmed',scene_verified=False,human_truth=False,independent_test=False,
            maximum_pts_error_s=error,selection='AI 6s sampled-frame visual screen, NOT semantic answer'))
        protected[str(Path(entry['native_clock']))]=sha(Path(entry['native_clock']))
        print(dict(prepared=ident,seconds=duration,centers=len(clean)),flush=True)
    base=root/'data/derived/two_athlete/heel_binary_comparison_v36'
    for name in ('resnet18-f37072fd.pth','receipt.json'):copy_checked(base/'model'/name,out/'model'/name)
    headbase=root/'data/derived/two_athlete/heel_contrast_ablation_v43';heads=[]
    for ordinal in range(3):
        folder=headbase/'jobs/2701/temporal_mean/add_contrast_BJJ'/str(ordinal);r=read(folder/'receipt.json')
        for name in ('weight.npy','bias.npy'):
            if sha(folder/name)!=r['arrays'][name]:raise ValueError('Frozen draft head changed')
            copy_checked(folder/name,out/'heads'/str(ordinal)/name)
        copy_checked(folder/'receipt.json',out/'heads'/str(ordinal)/'receipt.json');heads.append(str(ordinal))
        for p in folder.glob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected input changed')
    write(out/'data_plan.json',dict(frames=frames,protected=protected,model_path='model/resnet18-f37072fd.pth',
        model_sha256=sha(out/'model/resnet18-f37072fd.pth'),heads=heads,code_sha256=sha(Path(__file__)),
        optimizer_steps=0,encoder_updates=0,title_is_ground_truth=False,new_labels=0))
    write(out/'units.json',units);write(out/'sources.json',sources)
    write(out/'packet_draft.json',dict(clips=clips,frames=posters,media=media,
        taxonomy=read(root/'data/derived/two_athlete/heel_new_review_v38/packet/packet.json')['taxonomy']))


def propose(out):
    plan=read(out/'data_plan.json')
    if plan['code_sha256']!=sha(Path(__file__)):raise ValueError('Prepared code changed')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Prior source/model/answer changed')
    receipt=read(out/'feature_receipt.json')
    if sha(out/'frame_features.npy')!=receipt['arrays']['frame_features.npy']:raise ValueError('Features changed')
    units=read(out/'units.json');x=features_for_arms(np.load(out/'frame_features.npy',allow_pickle=False),units)['temporal_mean']
    logits=[]
    for ident in plan['heads']:
        folder=out/'heads'/ident;r=read(folder/'receipt.json')
        for name in ('weight.npy','bias.npy'):
            if sha(folder/name)!=r['arrays'][name]:raise ValueError('Copied head changed')
        logits.append(x@np.load(folder/'weight.npy',allow_pickle=False).T+np.load(folder/'bias.npy',allow_pickle=False))
    stacked=np.stack(logits).astype(np.float32);mean=stacked.mean(0);pred=mean.argmax(1).astype(np.int64)
    save_array(out/'head_logits.npy',stacked);save_array(out/'draft_logits.npy',mean);save_array(out/'draft_predictions.npy',pred)
    draft=read(out/'packet_draft.json')
    for c in draft['clips']:
        selected=[i for i,u in enumerate(units) if u['clip']==c['id']]
        c['draft_segments']=block_drafts([units[i] for i in selected],pred[selected],c['duration_s'])
    packet=dict(draft,schema='heel-semantic-packet-v34',purpose='new_source_development_review_pending_not_independent_test',
        model_assisted=True,independent_test=False,optimizer_approved=False,
        proposal_model=dict(role='mean logits of 3 frozen v43 heads; editable hypotheses only',
            calibrated=False,new_optimizer_steps=0,clinical_warning=False,accuracy_on_new_sources=None),
        sources_verified=False,future_context=True,realtime=False)
    packet['packet_id']=packet_id(packet);status=validate(blank(packet,'1'),packet,'1',False)
    write(out/'packet/packet.json',packet)
    write(out/'preparation_receipt.json',dict(clips=len(packet['clips']),seconds=sum(c['duration_s'] for c in packet['clips']),
        draft_segments=status['pending_segments'],positive_suggested_blocks=sum(s['suggested_label']=='heel_control_visible' for c in packet['clips'] for s in c['draft_segments']),
        native_centers=len(units),encoder_frames=receipt['frames'],optimizer_steps=0,encoder_updates=0,
        human_confirmed_segments=0,source_groups_verified=0,independent_test=False,
        packet_sha256=sha(out/'packet/packet.json'),sources_sha256=sha(out/'sources.json'),features_sha256=sha(out/'frame_features.npy')))
    print(read(out/'preparation_receipt.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=['prepare','propose'],required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,default=Path('output/heel_source_review_v50/review'))
    a=p.parse_args();prepare(a.root,a.output,Path('output/heel_source_review_v50/screen')) if a.action=='prepare' else propose(a.output)
