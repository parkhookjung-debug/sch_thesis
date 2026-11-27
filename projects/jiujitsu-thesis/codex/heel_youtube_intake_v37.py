"""CC-signaled new source intake and native-PTS visual screening; no labels."""
import argparse
import bisect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from heel_setup_geometry_probe_v1 import read,sha,write
from youtube_event_decode_v2 import decode

SELECTED={'DoPxa1Qp-tY':('heel_youtube_search_v37','Strong For Life Method'),
          'UaSqlrmlr3I':('heel_youtube_search_extra_v37','DanTheWolfman')}


def acquire(root,stage,output):
    sys.path.insert(0,str(root))
    from bjj_pilot.media import extract_timestamps
    output.mkdir(parents=True,exist_ok=True);inventory=[]
    for ident,(search,author) in SELECTED.items():
        found=stage/'output'/search/'metadata'/(ident+'.json');meta=read(found)
        if meta['id']!=ident or meta['channel']!=author or 'creative commons' not in meta['license'].lower():
            raise ValueError('CC publisher gate failed')
        folder=output/ident;folder.mkdir(exist_ok=True);source=folder/'source.mp4'
        receipt_path=folder/'receipt.json'
        if not receipt_path.exists():
            command=[str(root/'.venv/Scripts/python.exe'),'-B','-m','yt_dlp','--ignore-config','--no-playlist',
                '--no-progress','--no-overwrites','--socket-timeout','20','--retries','1','--fragment-retries','1',
                '--js-runtimes','node:D:/node.exe','--max-filesize','80M',
                '-f','bestvideo[vcodec^=avc1][height<=720][width<=1280]/bestvideo[ext=mp4][height<=720][width<=1280]',
                '-o',str(source),'--print-json',meta['webpage_url']]
            result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=240)
            if result.returncode or not source.exists():raise ValueError('Bounded intake failed: '+result.stderr[-500:])
            actual=json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))
            if actual['id']!=ident or actual['channel_id']!=meta['channel_id'] or actual['license']!=meta['license'] or source.stat().st_size>80*1024*1024:
                raise ValueError('Source publisher/license changed')
            if not 1<=actual['duration']<=180:raise ValueError('Source duration exceeds fixed budget')
            write(folder/'metadata.json',{k:actual.get(k) for k in ('id','title','channel','channel_id','license','duration','webpage_url','upload_date','width','height','fps')})
            write(receipt_path,dict(video_id=ident,source_sha256=sha(source),metadata_sha256=sha(folder/'metadata.json'),
                metadata_search_sha256=sha(found),license_signal=actual['license'],attribution_author=author,
                source_url=actual['webpage_url'],intended_use='local motion research and candidate review, no republication',
                copyright_chain_certified=False,human_truth=False,title_is_label=False,no_login=True,no_access_bypass=True))
        r=read(receipt_path)
        if sha(source)!=r['source_sha256'] or sha(folder/'metadata.json')!=r['metadata_sha256']:raise ValueError('Completed intake differs')
        timing_path=folder/'timestamps.json'
        if not timing_path.exists():
            timing=extract_timestamps(source,str(root/'tools/ffmpeg/bin/ffprobe.exe'))
            if timing['status']!='ok':raise ValueError('Native clock unavailable')
            timing.pop('path');write(timing_path,timing)
        timing=read(timing_path)
        if timing['sha256']!=sha(source):raise ValueError('Native timestamp source differs')
        times=[r['source_local_s'] for r in timing['frames']]
        span=min(float(meta['duration']),timing['source_end_s'])
        requested=np.linspace(1.,span-1.,12)
        indices=[max(0,bisect.bisect_right(times,float(t))-1) for t in requested]
        pixels=decode(source,sorted(set(indices)))
        sheet=Image.new('RGB',(1280,660),'white');draw=ImageDraw.Draw(sheet)
        font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
        draw.text((10,8),ident+' | native source screen | NOT human truth',font=font,fill='black')
        for i,index in enumerate(indices):
            x=i%4*320;y=55+i//4*200
            draw.text((x+5,y-23),f'{times[index]:.3f}s | frame {index}',font=font,fill='black')
            sheet.paste(Image.fromarray(pixels[index]).resize((320,180)),(x,y))
        path=folder/'screen.png'
        if path.exists():
            with Image.open(path) as old:
                if not np.array_equal(np.array(old),np.array(sheet)):raise ValueError('Screen replay differs')
        else:sheet.save(path)
        write(folder/'screen_receipt.json',dict(timestamp_sha256=sha(timing_path),screen_sha256=sha(path),
            native_indices=indices,native_times_s=[times[i] for i in indices],human_truth=False))
        inventory.append(dict(video_id=ident,url=meta['webpage_url'],author=author,title=meta['title'],
            metadata_duration_s=meta['duration'],native_source_end_s=timing['source_end_s'],source_sha256=sha(source),
            license_signal=meta['license'],human_truth=False,used_for_supervised_training=False,source_group_status='pending_visual_audit'))
        print(dict(intake_complete=ident,native_source_end_s=timing['source_end_s'],labelled=False),flush=True)
    write(output/'inventory.json',dict(sources=inventory,new_source_count=len(inventory),new_human_labels=0,
        new_video_supervised_optimizer_steps=0,title_is_ground_truth=False,code_sha256=sha(Path(__file__))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();acquire(a.root,Path(__file__).resolve().parent,a.output)
