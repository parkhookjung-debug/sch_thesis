"""Developer-only sampled-pose preview of the already-reviewed Tonon clip."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from heel_setup_geometry_probe_v1 import read,write,sha
from upper_duplicate_v1 import suppress

LOCAL=Path(__file__).parent
OUT=LOCAL/'output/heel_setup_pair_preview_v2'
PLAN=LOCAL/'output/heel_setup_pair_tonon_positive_plan_v1'
CACHE=LOCAL/'output/tonon_reviewed_pair_inference_v1/cache'
EDGES=((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))


def run():
    if OUT.exists():raise ValueError('New preview output required')
    OUT.mkdir(parents=True)
    rows=[r for r in read(LOCAL/'output/heel_setup_pair_comparison_v1/samples.json') if r['clip']=='tonon_reviewed']
    plan=read(PLAN/'plan.json');rendered=[]
    for r in rows:
        task=r['task'];raw=cv2.imdecode(np.fromfile(str(PLAN/'analysis_frames'/f"{task['key']}.png"),np.uint8),cv2.IMREAD_COLOR)
        if raw is None:raise ValueError('Missing raw image')
        overlay=raw.copy();people=suppress(read(CACHE/f"{task['key']}.json")['people'])['candidates']
        for i,p in enumerate(people):
            color=((80,210,70),(230,150,30),(80,80,240))[i%3]
            xy=np.array(p['xy']);scores=np.array(p['scores'])
            valid=np.isfinite(xy).all(1)&(scores>=.3)&(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<360)
            for a,b in EDGES:
                if valid[a] and valid[b]:cv2.line(overlay,tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)),color,2)
            for j in range(17):
                if valid[j]:
                    pos=tuple(np.rint(xy[j]).astype(int));cv2.circle(overlay,pos,3,color,-1)
                    if j in (11,12,13,14,15,16):cv2.putText(overlay,str(j),pos,cv2.FONT_HERSHEY_SIMPLEX,.3,(255,255,255),1)
        tile=Image.new('RGB',(1280,424),'#141619');draw=ImageDraw.Draw(tile)
        tile.paste(Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)),(0,28))
        tile.paste(Image.fromarray(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB)),(640,28))
        draw.text((10,8),f"RAW | source {task['source_pts_s']:.2f}s",fill='white')
        draw.text((650,8),'COCO17 CANDIDATES | ownership / IDs / sides NOT verified',fill='white')
        draw.text((10,396),f"Baseline: {r['baseline']['status']} | Upper chain: {r['variant']['status']}",fill='white')
        rendered.append(tile)
    for part,offset in enumerate((0,15,30),1):
        sheet=Image.new('RGB',(1280,424*4),'white')
        indices=[min(offset+k*3,len(rendered)-1) for k in range(4)]
        for i,index in enumerate(indices):sheet.paste(rendered[index],(0,424*i))
        sheet.save(OUT/f'comparison_{part:02d}.jpg',quality=92)
    # Each image is a diagnostic sample, not a claim of native frame-rate tracking.
    writer=cv2.VideoWriter(str(OUT/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1280,424))
    if not writer.isOpened():raise ValueError('Video writer failed')
    times=[t['time_s'] for t in plan['tasks']];duration=read(PLAN/'packet.json')['duration_s'];index=0
    try:
        for frame in range(round(duration*25)):
            while index+1<len(times) and times[index+1]<=frame/25:index+=1
            writer.write(cv2.cvtColor(np.array(rendered[index]),cv2.COLOR_RGB2BGR))
    finally:writer.release()
    write(OUT/'receipt.json',dict(clip='already-reviewed Tonon; developer-only display',
          pose_samples=len(rows),display_fps=25,sample_hold_max_s=.24,injury_diagnosis=False,
          files={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},
          prohibited_use='Do not show model overlays to reviewers before a new blind annotation'))
    print(OUT)


if __name__=='__main__':run()
