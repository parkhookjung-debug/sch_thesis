"""Native-clock dense sampling of six provisional sources, no semantic truth."""
from pathlib import Path
import bisect
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_decode_v2 import decode

SELECTED = ('Yg3-k-tEaxI','Hxnxl1YruU8','xnsPymfgZu4','EQxraY_GIkQ','EfBYDWe4SRE','otCtiQDiP1c')


def run(root, out):
    sys.path.insert(0, str(root)); from bjj_pilot.media import extract_timestamps
    base=root/'data/derived/two_athlete/heel_source_search_v49'
    inventory=read(base/'local_sources_D.json'); mapping={r['video_id']:r for r in inventory['sources']}
    protected=dict(read(base/'finalized/plan.json')['protected'])
    protected[str(base/'local_sources_D.json')]=sha(base/'local_sources_D.json')
    protected[str(base/'deployment_receipt.json')]=sha(base/'deployment_receipt.json')
    out.mkdir(parents=True,exist_ok=True); sources=[]; font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',14)
    for ident in SELECTED:
        entry=mapping[ident]; source=Path(entry['local_source']); folder=out/ident; folder.mkdir(exist_ok=True)
        if sha(source)!=entry['source_sha256']:raise ValueError('Acquired source changed')
        protected[str(source)]=sha(source)
        receipt=source.with_name('receipt.json');meta=source.with_name('metadata.json')
        for p in (receipt,meta):protected[str(p)]=sha(p)
        if 'creative commons' not in read(meta)['license'].lower():raise ValueError('CC signal missing')
        clock=folder/'timestamps.json'
        if not clock.exists():
            timing=extract_timestamps(source,str(root/'tools/ffmpeg/bin/ffprobe.exe'))
            if timing['status']!='ok':raise ValueError('Native timestamps unavailable')
            timing.pop('path');write(clock,timing)
        timing=read(clock)
        if timing['sha256']!=sha(source):raise ValueError('Native clock changed')
        times=[f['source_local_s'] for f in timing['frames']];duration=timing['source_end_s']
        requested=list(np.arange(0,duration,6.))+[max(0,duration-.5)]
        indices=sorted({max(0,bisect.bisect_right(times,float(t)+1e-8)-1) for t in requested})
        pixels=decode(source,indices); rows=[];rgb=folder/'frames';rgb.mkdir(exist_ok=True)
        for index in indices:
            p=rgb/(str(index)+'.png');picture=Image.fromarray(pixels[index])
            if p.exists():
                with Image.open(p) as old:
                    if not np.array_equal(np.asarray(old),np.asarray(picture)):raise ValueError('Screen frame changed')
            else:picture.save(p)
            rows.append(dict(native_index=index,time_s=times[index],image=str(p.resolve()),sha256=sha(p)))
        pages=[]
        for offset in range(0,len(rows),24):
            group=rows[offset:offset+24];height=40+int(np.ceil(len(group)/4))*162
            sheet=Image.new('RGB',(960,height),'white');draw=ImageDraw.Draw(sheet)
            draw.text((8,8),ident+' | native 6s sampling | NOT motion truth',font=font,fill='black')
            for j,row in enumerate(group):
                x=j%4*240;y=40+j//4*162
                draw.text((x+4,y),f"{row['time_s']:.2f}s | {row['native_index']}",font=font,fill='black')
                sheet.paste(Image.fromarray(pixels[row['native_index']]).resize((240,135)),(x,y+20))
            p=folder/f'page_{offset//24+1:02d}.png'
            if not p.exists():sheet.save(p)
            else:
                with Image.open(p) as old:
                    if not np.array_equal(np.asarray(old),np.asarray(sheet)):raise ValueError('Screen sheet changed')
            pages.append(dict(path=str(p.resolve()),sha256=sha(p)))
        write(folder/'screen.json',dict(video_id=ident,source_sha256=sha(source),native_clock_sha256=sha(clock),
            duration_s=duration,rows=rows,pages=pages,full_video_expert_review=False,scene_verified=False,
            human_truth=False,independent_source_verified=False))
        sources.append(dict(entry,native_clock=str(clock.resolve()),duration_s=duration,screen_frames=len(rows)))
        print(dict(screened=ident,native_frames=len(times),screen_samples=len(rows),duration_s=duration),flush=True)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Old source/model/answer changed')
    write(out/'receipt.json',dict(sources=sources,protected=protected,code_sha256=sha(Path(__file__)),
        sampled_frames=sum(r['screen_frames'] for r in sources),human_labels=0,optimizer_steps=0,
        screening_is_not_full_video_validation=True,independent_test=False))


if __name__=='__main__':run(Path('D:/Assign/JIUJITSU'),Path('output/heel_source_review_v50/screen'))
