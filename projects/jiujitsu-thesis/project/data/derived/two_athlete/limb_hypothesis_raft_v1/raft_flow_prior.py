"""Use cached past-to-current dense flow as a prior, never as observed joints."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from recovery_probe import read, digest

FB_MAX_PX = 1.5


def sample(field, point):
    height,width=field.shape[:2]
    x,y=point
    if not np.isfinite([x,y]).all() or not 0<=x<width-1 or not 0<=y<height-1:
        return None
    value=cv2.remap(field,np.asarray([[x]],np.float32),np.asarray([[y]],np.float32),
                    interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[0,0]
    return value if np.isfinite(value).all() else None


def dense_propagate(forward, backward, points, max_fb_px=FB_MAX_PX):
    if forward.shape!=backward.shape or forward.ndim!=3 or forward.shape[2]!=2:
        raise ValueError('Matching HxWx2 flow fields required')
    if not np.isfinite(max_fb_px) or max_fb_px<=0:
        raise ValueError('Invalid FB threshold')
    kept={}
    for joint,point in points.items():
        delta=sample(forward,point)
        if delta is None:continue
        target=np.asarray(point)+delta
        reverse=sample(backward,target)
        if reverse is not None and np.linalg.norm(delta+reverse)<=max_fb_px:
            kept[joint]=target.tolist()
    return kept


class DenseFlowPrior:
    def __init__(self, clip, cache):
        manifest=read(cache/'checkpoint.json')
        if manifest['status']!='complete':raise ValueError('Incomplete dense flow cache')
        self.indices={o['task']['pts_s']:i for i,o in enumerate(clip['observations'])}
        if len(self.indices)!=len(clip['observations']):raise ValueError('Repeated PTS')
        self.flows={};self.gray_hashes={}
        for key,record in manifest['completed'].items():
            if record['clip']!=clip['name']:continue
            file=cache/record['file']
            if digest(file)!=record['sha256']:raise ValueError('Changed dense flow')
            with np.load(file,allow_pickle=False) as data:
                self.flows[(record['from_index'],record['to_index'])]=(data['forward'],data['backward'])
            self.gray_hashes[record['from_index']]=record['from_gray_sha256']
            self.gray_hashes[record['to_index']]=record['to_gray_sha256']

    def __call__(self, previous, current, points, previous_pts, current_pts):
        if previous_pts not in self.indices or current_pts not in self.indices:
            raise ValueError('Unknown dense flow PTS')
        start,end=self.indices[previous_pts],self.indices[current_pts]
        if not start<end:raise ValueError('Noncausal dense flow query')
        for index,gray in ((start,previous),(end,current)):
            expected=self.gray_hashes.get(index)
            if expected is None:return {},False
            if hashlib.sha256(gray.tobytes()).hexdigest()!=expected:raise ValueError('Dense flow/image mismatch')
        kept={j:list(p) for j,p in points.items()}
        for index in range(start,end):
            fields=self.flows.get((index,index+1))
            if fields is None:return {},False
            kept=dense_propagate(*fields,kept)
        return kept,bool(np.array_equal(previous,current))
