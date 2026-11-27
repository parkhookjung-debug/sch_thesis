"""Native file-health sampling; sparse stills do not certify whole-clip scene eligibility."""
import argparse
import math
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from heel_setup_geometry_probe_v1 import read,sha,write


def sample_times(duration):
    if not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<=0:
        raise ValueError('Positive finite media duration required')
    return [duration*f for f in (.2,.5,.8)]


def health(source,out,root):
    out.mkdir(parents=True,exist_ok=True);records=[];panels=[]
    for path in sorted((source/'sources').glob('*/receipt.json')):
        receipt=read(path);video=path.with_name('source.mp4');probe=read(path.with_name('probe.json'))
        if sha(video)!=receipt['source_sha256']:raise ValueError('Source stream changed')
        duration=float(probe['format']['duration']);times=sample_times(duration);pictures=[]
        for t in times:
            result=subprocess.run([str(root/'tools/ffmpeg/bin/ffmpeg.exe'),'-v','error','-threads','2',
                '-ss',str(t),'-i',str(video),'-frames:v','1','-vf',
                'scale=480:270:force_original_aspect_ratio=decrease,pad=480:270:(ow-iw)/2:(oh-ih)/2',
                '-an','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],capture_output=True,timeout=60)
            if result.returncode or len(result.stdout)!=480*270*3:raise ValueError('Sample decode failed: '+receipt['video_id'])
            pictures.append(Image.fromarray(np.frombuffer(result.stdout,np.uint8).reshape(270,480,3)))
        row=dict(video_id=receipt['video_id'],source_sha256=receipt['source_sha256'],duration_s=duration,
                 sample_times_s=times,decoded_samples=3,approximate_seek_not_annotation_clock=True,
                 sparse_stills_do_not_certify_single_camera_or_exactly_two_people=True,human_joint_truth=False)
        records.append(row);panels.append((row,pictures))
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',15)
    for start in range(0,len(panels),4):
        page=Image.new('RGB',(1440,36+310*len(panels[start:start+4])),'white');draw=ImageDraw.Draw(page)
        draw.text((8,8),'Decoded source samples | NOT ground truth or whole-clip scene certification',font=font,fill='black')
        for i,(row,images) in enumerate(panels[start:start+4]):
            top=36+310*i
            draw.text((8,top),row['video_id']+f" | {row['duration_s']:.1f}s",font=font,fill='black')
            for c,pic in enumerate(images):
                page.paste(pic,(480*c,top+27))
                draw.text((480*c+8,top+2),f"{row['sample_times_s'][c]:.1f}s" if c else '',font=font,fill='black')
        p=out/f'page_{start//4+1:02d}.png'
        if not p.exists():page.save(p)
        else:
            with Image.open(p) as old:
                if not np.array_equal(np.asarray(old),np.asarray(page)):raise ValueError('Sample sheet changed')
    write(out/'receipt.json',dict(files=records,source_files_decoded=len(records),decoded_samples=3*len(records),
        total_duration_s=sum(r['duration_s'] for r in records),code_sha256=sha(Path(__file__)),
        pages={p.name:sha(p) for p in out.glob('page_*.png')},joint_annotations=0,training_steps=0))
    print(dict(decoded_files=len(records),sample_frames=3*len(records)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();health(a.source,a.output,Path('D:/Assign/JIUJITSU'))
