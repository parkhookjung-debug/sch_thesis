"""Scientific overlay of saved initial masks and annotated visible joints."""
from pathlib import Path
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(r'D:\Assign\JIUJITSU'); BASE=ROOT/'data/derived/two_athlete'; F9=BASE/'followup9_v111'
sys.path.insert(0,str(ROOT/'tools/two_athlete'))
import eval_v78 as e8
ann=e8.load_slot(BASE/'eval_v98_merged/v99_38g/annotations',1)
font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',19)
small=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',15)
W,H=520,293; canvas=Image.new('RGB',(3*W,2*(H+65)+42),'white'); draw=ImageDraw.Draw(canvas)
for row,(g,t) in enumerate([('G04','T2'),('G27','T1')]):
    pr=json.loads((F9/'prompts/dev'/f'{g}.json').read_text(encoding='utf-8')); k=pr['kstar']
    rgb=Image.open(BASE/'eval_keyframes_v79/packets'/g/'frames'/f'{k:05d}.png').convert('RGB')
    lab=np.asarray(Image.open(F9/'track'/t/'dev'/g/f'kf_{k:05d}.png'))
    athletes={a['athlete_id']:a for a in next(f for f in ann[g]['frames'] if f['source_frame_index']==k)['athletes']}
    for col in range(3):
        ar=np.asarray(rgb).copy()
        if col:
            mask=(lab & col)>0
            ar[mask]=(ar[mask]*.55+np.array([40,220,240])*.45).astype(np.uint8)
        panel=Image.fromarray(ar).resize((W,H)); pd=ImageDraw.Draw(panel)
        for aid in 'AB':
            color=('#179533' if (col==0 and aid=='A') or (col>0 and aid==('A' if col==1 else 'B')) else '#eb3434')
            for p in athletes[aid]['keypoints'].values():
                if p.get('xy') is None or p.get('occlusion')!='L0': continue
                x=p['xy'][0]*W/rgb.width; y=p['xy'][1]*H/rgb.height
                pd.ellipse((x-4,y-4,x+4,y+4),fill=color,outline='white',width=1)
        y=row*(H+65)
        title=['원본: A 초록점 / B 빨간점','선수 A 시작 마스크','선수 B 시작 마스크'][col]
        draw.text((col*W+8,y+5),f'{g} {t}, frame {k} | {title}',fill='black',font=small)
        canvas.paste(panel,(col*W,y+32))
        if col:
            aid='A' if col==1 else 'B'; other='B' if aid=='A' else 'A'; mask=(lab & col)>0
            def hits(a):
                pts=[p['xy'] for p in athletes[a]['keypoints'].values() if p.get('xy') is not None and p.get('occlusion')=='L0']
                return sum(bool(mask[int(round(y)),int(round(x))]) for x,y in pts if 0<=round(y)<mask.shape[0] and 0<=round(x)<mask.shape[1]),len(pts)
            own=hits(aid); peer=hits(other)
            draw.text((col*W+8,y+H+37),f'자기 가시점 {own[0]}/{own[1]}, 상대 가시점 {peer[0]}/{peer[1]} 포함',font=small,fill='black')
draw.text((8,2*(H+65)+8),'저장된 시작 마스크 진단. 마스크 패널: 자기 가시점=초록, 상대 가시점=빨강. 점 포함 비율은 픽셀 분할 정확도가 아님.',font=small,fill='black')
target=Path(__file__).with_suffix('.png'); canvas.save(target); print(target)
