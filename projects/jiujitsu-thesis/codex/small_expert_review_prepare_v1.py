"""Freeze three preselected raw frames; never create human answers from predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from small_expert_review_v1 import KEYS, SETTINGS, canonical, packet_id


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def prepare(source,output,ffmpeg):
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Refusing to overwrite a review packet')
    registered=read(source/'preregistration.json')['expert_frame_keys']
    if list(KEYS)!=registered:raise ValueError('Changed preselected expert frames')
    methods=['BUCTD_independent80','RTMO','PMPose_no_mask','cross_model','cross_model_temporal']
    packet=dict(schema=1,source_url='https://www.youtube.com/watch?v=-j_IZ7OVQGM',
        source_title='The Small Change That Will Transform Your Heel Hook',
        source_permission='unverified; local development review only, no training or redistribution',
        scope='three preselected frames in one adapted development segment, not an untouched test',
        identity_protocol='A = initially left athlete in purple top; B = initially right athlete in black top. Retain these identities across frames; uncertain ownership must remain unknown.',
        methods=methods,settings=SETTINGS,frames=[])
    predictions={};inputs={}
    for key in KEYS:
        report_path=source/'report'/f'{key}.json';rtmo_path=source/'rtmo'/f'{key}.json'
        report=read(report_path);task=report['task'];image=Path(task['image'])
        if (task['key']!=key or (task['width'],task['height'])!=(640,360)
            or sha(image)!=task['image_sha256']):raise ValueError('Raw image provenance mismatch')
        candidates=read(rtmo_path)['candidates']
        if len(candidates)!=2:raise ValueError('Input target row count changed')
        packet['frames'].append({k:task[k] for k in ('key','frame','pts_s','width','height','image_sha256','source_video_sha256')})
        predictions[key]=dict(target_noses=[c['xy'][0] for c in candidates],
            conditions={m:report['conditions'][m] for m in methods})
        inputs[key]=dict(report_sha256=sha(report_path),rtmo_sha256=sha(rtmo_path))
    output.mkdir(parents=True);(output/'frames').mkdir()
    for f in packet['frames']:
        shutil.copyfile(read(source/'report'/f"{f['key']}.json")['task']['image'],output/'frames'/f"{f['key']}.png")
    subprocess.run([str(ffmpeg),'-v','error','-nostdin','-i',str(source/'raw_context.mp4'),
        '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(output/'context.mp4')],check=True)
    packet['context_sha256']=sha(output/'context.mp4')
    packet['predictions_sha256']=hashlib.sha256(canonical(predictions)).hexdigest()
    packet['input_hashes']=inputs
    packet['packet_id']=packet_id(packet)
    (output/'packet.json').write_bytes(canonical(packet))
    (output/'predictions.json').write_bytes(canonical(predictions))
    print(json.dumps(dict(packet_id=packet['packet_id'],frames=len(packet['frames']),human_answers=0,output=str(output))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--ffmpeg',type=Path,required=True)
    a=p.parse_args();prepare(a.source,a.output,a.ffmpeg)
