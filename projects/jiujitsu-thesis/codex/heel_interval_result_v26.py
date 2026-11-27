"""Freeze a real submitted interval correction without rewriting old answers."""
import argparse
from pathlib import Path
from heel_interval_v26 import reference_export,packet_id
from heel_setup_geometry_probe_v1 import read,sha,write


def freeze(packet_path,answers,output):
    packet=read(packet_path/'packet.json');access=read(answers/'access.json')
    raw=dict(packet);ident=raw.pop('packet_id')
    if packet_id(raw)!=ident:raise ValueError('Packet changed')
    for f in packet['frames']:
        if sha(packet_path/'frames'/(f['key']+'.png'))!=f['image_sha256']:raise ValueError('Poster changed')
    for m in packet['media'].values():
        if sha(packet_path/m['video'])!=m['sha256']:raise ValueError('Video changed')
    if access['qa'] is not False or access['packet_id']!=packet['packet_id']:raise ValueError('Wrong annotation store')
    head=answers/'reviewer_1/head.json';head_sha=sha(head);revision=read(head)['revision']
    if not isinstance(revision,str) or len(revision)!=64 or any(x not in '0123456789abcdef' for x in revision):raise ValueError('Invalid revision')
    path=answers/'reviewer_1/revisions'/(revision+'.json')
    if sha(path)!=revision:raise ValueError('Revision changed')
    commit=read(path);export=reference_export(packet,commit['review'])
    if sha(head)!=head_sha:raise ValueError('Reviewer edited during snapshot')
    output.mkdir(parents=True,exist_ok=True)
    write(output/'snapshot.json',dict(packet=packet,review=commit['review'],revision=revision))
    write(output/'reference.json',export)
    summary=dict(segments=sum(len(r['segments']) for r in export['rows']),
        label_seconds={label:sum(s['end_s']-s['start_s'] for r in export['rows'] for s in r['segments'] if s['label']==label)
                       for label in ('entanglement','heel_control_visible','other_or_none','unassessable')},
        onset_evaluable=sum(s['onset_evaluable'] for r in export['rows'] for s in r['segments']),
        event_annotations=sum(len(r['events']) for r in export['rows']), independent_accuracy=None,
        source='single_reviewer_model_assisted_development',clinical_results=None,training_steps=0)
    write(output/'receipt.json',dict(summary=summary,head_sha256=head_sha,revision=revision,
        packet_sha256=sha(packet_path/'packet.json'),answers_changed=False,code_sha256=sha(Path(__file__))))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--answers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();freeze(a.packet,a.answers,a.output)
