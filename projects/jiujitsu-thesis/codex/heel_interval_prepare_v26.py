"""Reuse six existing raw clips and weak-model scores as editable proposals."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_interval_v26 import packet_id
from small_expert_review_install_v1 import copy_checked

ROOT=Path('D:/Assign/JIUJITSU')
OLD=ROOT/'data/derived/two_athlete/heel_event_reference_v4'


def proposed_segments(windows,scores,duration):
    by_key={r['key']:r for r in scores}
    if len(by_key)!=len(scores) or set(by_key)!={w['key'] for w in windows}:raise ValueError('Prediction/window key mismatch')
    positive=[]
    for w in windows:
        p=by_key[w['key']]
        if not 0<=p['weak_grip_score']<=1 or p['calibrated'] is not False:raise ValueError('Unexpected weak scores')
        if p['weak_grip_score']>=.5:
            a,b=max(0.,w['start_s']),min(duration,w['end_s'])
            if a>=b:raise ValueError('Window outside review clip')
            if positive and a<=positive[-1][1]:positive[-1][1]=max(positive[-1][1],b)
            else:positive.append([a,b])
    bounds=sorted({0.,duration,*(v for x in positive for v in x)})
    return [dict(id='draft_'+str(i),start_s=a,end_s=b,
        suggested_label='heel_control_visible' if any(x<=a and b<=y for x,y in positive) else 'unreviewed',
        verified=False,provenance='existing_uncalibrated_weak_model_not_human_GT')
        for i,(a,b) in enumerate(zip(bounds,bounds[1:]))]


def prepare(output):
    output.mkdir(parents=True,exist_ok=True);target=output/'packet';target.mkdir(exist_ok=True)
    old=read(OLD/'packet/blind_packet.json');private=read(OLD/'private_manifest.json')
    windows=read(OLD/'inputs/windows.json');scores=read(OLD/'private_predictions/coarse_uniform_windows.json')
    protected={str(OLD/n):sha(OLD/n) for n in ('packet/blind_packet.json','private_manifest.json',
               'inputs/windows.json','private_predictions/coarse_uniform_windows.json')}
    clips=[];frames=[];media={}
    for c in old['clips']:
        source=next(x for x in private['clips'] if x['id']==c['id'])
        video=OLD/'packet'/c['video'];poster=OLD/'packet'/c['poster']
        if sha(video)!=source['video_sha256']:raise ValueError('Legacy video changed')
        copy_checked(video,target/'media'/(c['id']+'.mp4'));copy_checked(poster,target/'frames'/(c['id']+'.png'))
        protected[str(video)]=sha(video);protected[str(poster)]=sha(poster)
        draft=proposed_segments([w for w in windows if w['clip']==c['id']],
                               [p for p in scores if p['case']==c['id']],c['duration_s'])
        matches=[]
        for path in (OLD/'screening').glob('*/timestamps.json'):
            timing=read(path)
            if timing['sha256']==source['source_sha256']:matches.append((path,timing))
        if len(matches)!=1:raise ValueError('Ambiguous source timestamp table')
        timing_path,timing=matches[0];protected[str(timing_path)]=sha(timing_path)
        native=timing['frames'][source['native_start_index']:source['native_end_index_exclusive']]
        times=[max(0.,f['source_local_s']-source['source_range'][0]) for f in native]
        clips.append(dict(id=c['id'],duration_s=c['duration_s'],draft_segments=draft,frame_times_s=times))
        frames.append(dict(key=c['id'],image_sha256=sha(poster)))
        media[c['id']]=dict(video='media/'+c['id']+'.mp4',sha256=sha(video))
    packet=dict(schema='heel-interval-packet-v26',clips=clips,frames=frames,media=media,
        purpose='development_annotation_not_independent_evaluation',model_assisted=True,
        independent_test=False,optimizer_approved=False,release_model_trained=False,tap_model_trained=False)
    packet['packet_id']=packet_id(packet);write(target/'packet.json',packet)
    write(output/'provenance.json',dict(protected=protected,source_clips=private['clips'],
        same_source_group_cases=['case01','case02'],original_sources=5,reused_sources_not_new=True,
        prior_weak_model='coarse_uniform_control',threshold=.5,calibrated=False,
        proposal_rule='union of existing positive 1.28s windows; low score left unreviewed, never negative',
        native_review_pts_verified_by_v4=True,original_rights_unchanged=True,all_split='development',
        new_model_calls=0,training_steps=0,human_answers_changed=False,code_sha256=sha(Path(__file__))))
    print(dict(clips=len(clips),duration_s=sum(c['duration_s'] for c in clips),
        suggested_control_segments=sum(s['suggested_label']=='heel_control_visible' for c in clips for s in c['draft_segments']),
        human_confirmed_segments=0,new_model_calls=0,training_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);prepare(p.parse_args().output)
