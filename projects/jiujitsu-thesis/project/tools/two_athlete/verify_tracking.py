"""Validate result integrity and export non-prompt frames for human inspection."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser()
    for key in ('run','ffmpeg','ffprobe'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    records=json.loads((a.run/'tracks.json').read_text())
    summary=json.loads((a.run/'summary.json').read_text())
    assert len(records)==summary['frames']==2418
    assert all(r['source_frame_index']==i for i,r in enumerate(records))
    assert all(x['decoded_pts_s']<y['decoded_pts_s'] for x,y in zip(records,records[1:]))
    assert all([obj['athlete_id'] for obj in r['athletes']]==['A','B'] for r in records)
    assert all([obj['model_object_id'] for obj in r['athletes']]==[0,1] for r in records)
    actual_resets=[r['source_frame_index'] for r in records if r['manual_reinitialization']]
    assert actual_resets==summary['manual_prompt_frames']
    counts={}
    for r in records:
        for obj in r['athletes']:
            key=obj['athlete_id']+':'+obj['state']
            counts[key]=counts.get(key,0)+1
            assert obj['keypoints'] is None
    assert counts==summary['state_counts']
    mask_count=0
    for path in (a.run/'masks').glob('*.png'):
        data=np.asarray(Image.open(path))
        assert set(np.unique(data)) <= {0,1,2}
        record=records[int(path.stem)]
        for slot,obj in enumerate(record['athletes'],1):
            assert np.count_nonzero(data==slot)==obj['mask_area_px']
        mask_count+=1
    video=a.run/'athlete_tracking.mp4'
    subprocess.run([str(a.ffmpeg),'-v','error','-i',str(video),'-f','null','-'],check=True)
    info=json.loads(subprocess.check_output([str(a.ffprobe),'-v','error','-count_frames',
          '-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames',
          '-of','json',str(video)],text=True))
    assert int(info['streams'][0]['nb_read_frames'])==len(records)
    cap=cv2.VideoCapture(str(video))
    selected=[]
    images=[]
    for t in (2,6,10,14,18,22,28,36,44,54,64,76):
        index=min(range(len(records)),key=lambda i:abs(records[i]['relative_time_s']-t))
        assert index not in actual_resets
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,frame=cap.read()
        if not ok: raise RuntimeError(index)
        im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        im.save(a.run/f'audit_{index:05d}.jpg',quality=94)
        im.thumbnail((640,400))
        images.append(im)
        selected.append(index)
    cap.release()
    sheet=Image.new('RGB',(1280,2400))
    for i,im in enumerate(images): sheet.paste(im,((i%2)*640,(i//2)*400))
    sheet.save(a.run/'between_prompts.jpg',quality=94)
    result={'integrity_checks_passed':True,'frames':len(records),'mask_files_checked':mask_count,
            'manual_prompt_frames':actual_resets,'non_prompt_visual_audit_frames':selected,
            'warning':'Integrity checks are NOT tracking accuracy, mask IoU, IDF1 or HOTA.'}
    (a.run/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
