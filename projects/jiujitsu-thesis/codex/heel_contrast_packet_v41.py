"""Native contrast review, using a frozen non-promoted head; no new truth."""
import argparse
import bisect
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from heel_binary_core_v36 import features_for_arms,window_schedule
from heel_new_review_v38 import drafts_from_model
from heel_semantic_v34 import blank,validate,packet_id
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from heel_youtube_search_v37 import command,FIELDS

RANGES=[('contrast01','7v9tVMKWzz4',0.,8.,'BJJ'),
        ('contrast02','7v9tVMKWzz4',8.,16.,'BJJ'),
        ('contrast03','7v9tVMKWzz4',16.,24.,'BJJ'),
        ('aux01','buX0Q8_zPOQ',10.,22.,'Sambo_auxiliary'),
        ('aux02','buX0Q8_zPOQ',30.,42.,'Sambo_auxiliary')]


def check_cc(meta,prior):
    if meta['id']!=prior['id'] or meta['channel_id']!=prior['channel_id'] or meta['license']!=prior['license']:
        raise ValueError('Publisher or license signal changed')
    if 'creative commons' not in (meta.get('license') or '').lower():
        raise ValueError('Public CC signal required')


def audit(root,out):
    out.mkdir(parents=True,exist_ok=True)
    prior=read(root/'data/derived/two_athlete/youtube_event_diversity_v2/intake/7v9tVMKWzz4/metadata.json')
    fresh=command(root,'--skip-download','--dump-single-json',prior['webpage_url'])
    meta={k:fresh.get(k) for k in FIELDS};check_cc(meta,prior)
    write(out/'cobrinha_metadata_audit.json',dict(meta,audit_date='2026-10-07',no_download=True))


def prepare(root,out):
    sys.path.insert(0,str(root)); from bjj_pilot.media import extract_timestamps
    from youtube_event_decode_v2 import decode
    stage=Path(__file__).resolve().parent
    local=stage/'output/heel_hard_negative_v41/intake/buX0Q8_zPOQ'
    old=root/'data/derived/two_athlete/youtube_event_diversity_v2'
    locations={'7v9tVMKWzz4':(old/'intake/7v9tVMKWzz4',old/'screen/7v9tVMKWzz4/timestamps.json'),
               'buX0Q8_zPOQ':(local,local/'timestamps.json')}
    check_cc(read(out/'cobrinha_metadata_audit.json'),read(locations['7v9tVMKWzz4'][0]/'metadata.json'))
    target=out/'packet'; (target/'media').mkdir(parents=True,exist_ok=True); (target/'frames').mkdir(exist_ok=True)
    frames=[]; units=[]; clips=[]; posters=[]; media={}; sources=[]; protected={}
    for ident,vid,start,end,domain in RANGES:
        folder,timing_path=locations[vid]; source=folder/'source.mp4'; meta=read(folder/'metadata.json'); receipt=read(folder/'receipt.json')
        if sha(source)!=receipt['source_sha256'] or sha(folder/'metadata.json')!=receipt['metadata_sha256']:
            raise ValueError('Retained source differs')
        timing=read(timing_path)
        if timing['sha256']!=sha(source):raise ValueError('Native source clock differs')
        times=[r['source_local_s'] for r in timing['frames']]
        a=bisect.bisect_left(times,start-1e-8); b=bisect.bisect_left(times,end-1e-8)
        if not 0<=a<b<len(times):raise ValueError('Contrast range outside native clock')
        duration=times[b]-times[a]; local_times=[t-times[a] for t in times[a:b]]
        video=target/'media'/(ident+'.mp4')
        filters=f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2'
        result=subprocess.run([str(root/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-threads','2','-i',str(source),
            '-vf',filters,'-an','-fps_mode','passthrough','-c:v','libx264','-preset','fast','-crf','18',
            '-pix_fmt','yuv420p','-movflags','+faststart','-n',str(video)],capture_output=True,timeout=180)
        if result.returncode:raise ValueError('Review encoding failed')
        encoded=extract_timestamps(video,str(root/'tools/ffmpeg/bin/ffprobe.exe'))
        if encoded['status']!='ok' or len(encoded['frames'])!=len(local_times):raise ValueError('Review frame count differs')
        error=max(abs(t-f['source_local_s']) for t,f in zip(local_times,encoded['frames']))
        if error>.002:raise ValueError('Review clock drift')
        group='cobrinha_footlock_7v9t' if domain=='BJJ' else 'battlebeetle_marina_sambo_pending_session_audit'
        windows=window_schedule(local_times,duration); wanted=sorted({a+i for w in windows for i in w['native_indices']})
        pixels=decode(source,wanted); tokens={}; rgb=out/'rgb_frames'/ident;rgb.mkdir(parents=True,exist_ok=True)
        for index in wanted:
            path=rgb/(str(index)+'.png');Image.fromarray(pixels[index]).save(path);tokens[index]=len(frames)
            frames.append(dict(clip=ident,native_index=index-a,source_frame_index=index,source_local_s=times[index],
                               image=str(path.resolve()),image_sha256=sha(path)))
        for w in windows:
            rows=[tokens[a+i] for i in w['native_indices']]
            units.append(dict(key=ident+'_'+w['key'],clip=ident,source_group=group,start_s=w['start_s'],end_s=w['end_s'],
                              frame_rows=rows,center_frame_row=rows[8],reference_time_s=local_times[w['native_indices'][8]]))
        poster=target/'frames'/(ident+'.png');Image.fromarray(pixels[wanted[len(wanted)//2]]).save(poster)
        clips.append(dict(id=ident,display_name=('주짓수 대조 ' if domain=='BJJ' else '보조 대조 ')+ident[-2:],
                          duration_s=duration,frame_times_s=local_times,draft_segments=[]))
        posters.append(dict(key=ident,image_sha256=sha(poster)));media[ident]=dict(video='media/'+ident+'.mp4',sha256=sha(video))
        sources.append(dict(id=ident,video_id=vid,domain=domain,source_group=group,
            source_url=meta['webpage_url'],author=meta['channel'],source_sha256=sha(source),source_range=[times[a],times[b]],
            domain_basis='publisher BJJ identity and visible two-person gi drill' if domain=='BJJ' else
                'red-jacket grappling setting, BJJ identity unconfirmed; auxiliary only',
            source_group_reason='previously unlabeled Cobrinha source, never a new independent test' if domain=='BJJ' else
                'conservatively joined prior red-jacket auxiliary gym group; session identity provisional',
            maximum_pts_error_s=error,human_truth=False,independent_test=False))
        for p in (source,folder/'metadata.json',folder/'receipt.json',timing_path):protected[str(p)]=sha(p)
        print(dict(prepared=ident,seconds=duration,domain=domain),flush=True)
    base=root/'data/derived/two_athlete/heel_new_review_v38'
    for name in ('resnet18-f37072fd.pth','receipt.json'):copy_checked(base/'model'/name,out/'model'/name)
    for name in ('weight.npy','bias.npy','receipt.json'):protected[str(base/'proposal_head'/name)]=sha(base/'proposal_head'/name)
    for version in ('heel_interval_v26','heel_semantic_v34','heel_new_review_v38'):
        p=root/'data/annotations'/version/'reviewer_1/head.json';protected[str(p)]=sha(p)
    protected[str(out/'cobrinha_metadata_audit.json')]=sha(out/'cobrinha_metadata_audit.json')
    write(out/'data_plan.json',dict(frames=frames,protected=protected,model_path='model/resnet18-f37072fd.pth',
        model_sha256=sha(out/'model/resnet18-f37072fd.pth'),proposal_head=str(base/'proposal_head'),
        encoder_updates=0,optimizer_steps=0,code_sha256=sha(Path(__file__))))
    write(out/'units.json',units);write(out/'sources.json',sources)
    write(out/'packet_draft.json',dict(clips=clips,frames=posters,media=media,
        taxonomy=read(base/'packet/packet.json')['taxonomy']))


def propose(out):
    plan=read(out/'data_plan.json')
    if plan['code_sha256']!=sha(Path(__file__)):raise ValueError('Prepared packet code differs')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Protected input changed')
    feature=read(out/'feature_receipt.json')
    if sha(out/'frame_features.npy')!=feature['arrays']['frame_features.npy']:raise ValueError('Frozen features differ')
    units=read(out/'units.json');x=features_for_arms(np.load(out/'frame_features.npy',allow_pickle=False),units)['temporal_mean']
    head=Path(plan['proposal_head']);receipt=read(head/'receipt.json')
    for name in ('weight.npy','bias.npy'):
        if sha(head/name)!=receipt['arrays'][name]:raise ValueError('Frozen non-promoted draft head differs')
    logits=x@np.load(head/'weight.npy',allow_pickle=False).T+np.load(head/'bias.npy',allow_pickle=False)
    from heel_hook_rgb_probe_v1 import save_array
    save_array(out/'draft_logits.npy',logits.astype(np.float32));save_array(out/'draft_predictions.npy',logits.argmax(1).astype(np.int64))
    draft=read(out/'packet_draft.json')
    for c in draft['clips']:
        selected=[i for i,u in enumerate(units) if u['clip']==c['id']]
        c['draft_segments']=drafts_from_model([units[i] for i in selected],logits[selected].argmax(1),c['duration_s'])
    packet=dict(draft,schema='heel-semantic-packet-v34',purpose='development_annotation_not_independent_evaluation',
        model_assisted=True,independent_test=False,optimizer_approved=False,source_domains_separate=True,
        proposal_model=dict(role='v38 frozen editable proposal only; rejected v40 constant-output models not used',
                            calibrated=False,new_optimizer_steps=0,clinical_warning=False))
    packet['packet_id']=packet_id(packet);status=validate(blank(packet,'1'),packet,'1',False)
    write(out/'packet/packet.json',packet)
    write(out/'preparation_receipt.json',dict(clips=len(packet['clips']),seconds=sum(c['duration_s'] for c in packet['clips']),
        draft_segments=status['pending_segments'],human_confirmed_segments=0,optimizer_steps=0,encoder_updates=0,
        packet_sha256=sha(out/'packet/packet.json'),feature_sha256=sha(out/'frame_features.npy'),
        source_sha256=sha(out/'sources.json'),independent_test=False,title_is_ground_truth=False))
    print(read(out/'preparation_receipt.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('audit','prepare','propose'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='audit':audit(a.root,a.output)
    elif a.action=='prepare':prepare(a.root,a.output)
    else:propose(a.output)
