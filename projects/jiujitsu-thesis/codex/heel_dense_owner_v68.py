"""DINO appearance-path hypotheses; not instance masks, anatomy or verified IDs."""
import numpy as np
from lower_owner_temporal_v19 import apply_proposal

METHODS=('input_slot','prototype_current','geometry_current','graph_current','prototype_history','graph_history','graph_history_selective')
SETTINGS=dict(schema='heel-dense-owner-v68',input_size=896,scene_resize=[504,896],pad_top_bottom=196,
    scene_patch_rows=[14,50],patch_grid=[36,64],native_patch_size=10,feature_dimension=768,
    torso_seed_score=.3,seed_grid=[.35,.5,.65],minimum_exclusive_seed_cells=3,
    graph_box_margin_px=32,neighbors=8,edge_base=.1,edge_owner_penalty=.25,
    prototype_margin=.05,history_assignment_margin=.05,graph_relative_margin=.10,
    history_max_s=1.,history_max_frames=3,history='past upper prototypes matched one-to-one to current prototypes; abstain if ambiguous',
    graph='SciPy Dijkstra over local contextual feature cosine costs; rival seed barriers; NOT foreground segmentation',
    geometry_control='same nodes/seeds/barriers but pure geometric step length',
    fallback='unchanged input slot on unsupported owner proposal; selective arm keeps owner unknown',
    coordinates_changed=False,joint_kind_changed=False,anatomical_side_verified=False,
    persistent_athlete_ids=False,measurement_eligible=False,training_steps=0,independent_test=False)


def unit(x):
    x=np.asarray(x,np.float32); norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or (norm<=1e-8).any(): raise ValueError('Finite nonzero descriptor required')
    return (x/norm).astype(np.float32)


def cell(xy):
    xy=np.asarray(xy,float)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or not 0<=xy[0]<640 or not 0<=xy[1]<360: return None
    x,y=np.floor(xy/10).astype(int); return int(y*64+x)


def seeds(people):
    if len(people)!=2: return None
    result=[]
    for p in people:
        xy=np.asarray(p['xy'],float); s=np.asarray(p['scores'],float)
        if xy.shape!=(17,2) or s.shape!=(17,): raise ValueError('Native COCO17 required')
        if any(not np.isfinite(xy[j]).all() or not np.isfinite(s[j]) or s[j]<.3 or cell(xy[j]) is None for j in (5,6,11,12)): return None
        candidates=[]
        for v in (.35,.5,.65):
            for u in (.35,.5,.65):
                left=(1-v)*xy[5]+v*xy[11]; right=(1-v)*xy[6]+v*xy[12]
                index=cell((1-u)*left+u*right)
                if index is not None: candidates.append(index)
        result.append(sorted(set(candidates)))
    shared=set(result[0])&set(result[1]); result=[sorted(set(r)-shared) for r in result]
    return result if all(len(r)>=3 for r in result) else None


def prototypes(features,seed):
    f=np.asarray(features,np.float32)
    if f.shape!=(36,64,768) or not np.isfinite(f).all() or not np.allclose(np.linalg.norm(f,axis=-1),1,atol=1e-5): raise ValueError('Unit dense scene features required')
    if seed is None: return None
    return unit(np.stack([f.reshape(-1,768)[r].mean(0) for r in seed]))


def bridge(current,past):
    current=np.asarray(current,np.float32); past=np.asarray(past,np.float32)
    if current.shape!=(2,768) or past.shape!=(2,768): raise ValueError('Two current/past prototypes required')
    cost=1-current@past.T; order=min(((0,1),(1,0)),key=lambda p:(sum(float(cost[i,p[i]]) for i in (0,1)),p))
    supported=all(cost[i,1-j]-cost[i,j]>=.05 and cost[1-i,j]-cost[i,j]>=.05 for i,j in enumerate(order))
    return dict(mapping=list(order) if supported else None,costs=cost.tolist(),identity_verified=False)


def history_prototypes(current,past):
    if current is None: return None,[]
    bank=[current]; records=[]
    for proto in past:
        if proto is None:
            records.append(dict(mapping=None,reason='missing_past_seeds')); continue
        b=bridge(current,proto); records.append(b)
        if b['mapping'] is not None: bank.append(proto[b['mapping']])
    return unit(np.mean(bank,axis=0)),records


def allowed_cells(people):
    yy,xx=np.mgrid[:36,:64]; x=(xx+.5)*10; y=(yy+.5)*10; boxes=[]
    for p in people:
        box=np.asarray(p['box_xyxy'],float)
        if box.shape!=(4,) or not np.isfinite(box).all() or box[2]<=box[0] or box[3]<=box[1]: raise ValueError('Detector box required')
        boxes.append(box)
    if not boxes: return np.zeros(2304,bool)
    boxes=np.stack(boxes); lo=boxes[:,:2].min(0)-32; hi=boxes[:,2:].max(0)+32
    return ((x>=lo[0])&(x<=hi[0])&(y>=lo[1])&(y<=hi[1])).ravel()


def graph_costs(features,people,seed,proto,geometry=False):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    f=np.asarray(features,np.float32).reshape(2304,768); allowed=allowed_cells(people)
    if seed is None or proto is None: return np.full((2,2304),np.inf)
    yy,xx=np.mgrid[:36,:64]; result=[]
    for owner in (0,1):
        use=allowed.copy(); use[seed[1-owner]]=False; use[seed[owner]]=True
        rows=[]; cols=[]; weights=[]; affinity=f@proto[owner]
        for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
            ny,nx=yy+dy,xx+dx; inside=(ny>=0)&(ny<36)&(nx>=0)&(nx<64)
            a=(yy[inside]*64+xx[inside]).ravel(); b=(ny[inside]*64+nx[inside]).ravel()
            keep=use[a]&use[b]; a,b=a[keep],b[keep]
            length=float(np.hypot(dx,dy))
            if geometry: w=np.full(len(a),length)
            else:
                cosine=np.clip(np.einsum('ij,ij->i',f[a],f[b]),-1,1)
                own=np.clip((affinity[a]+affinity[b])/2,-1,1)
                w=length*(.1+1-cosine+.25*(1-own))
            rows.extend((a,b)); cols.extend((b,a)); weights.extend((w,w))
        graph=coo_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),shape=(2304,2304)).tocsr()
        dist=dijkstra(graph,directed=False,indices=seed[owner],min_only=True)
        dist[~use]=np.inf; result.append(dist)
    return np.stack(result)


def propose(points,features,proto,costs=None):
    owners=[]; records=[]; f=np.asarray(features,np.float32).reshape(2304,768)
    for p in points:
        index=cell(p['xy']); winner=None; gap=None; values=None
        if index is not None and proto is not None:
            if costs is None:
                values=(f[index]@proto.T).astype(float); best=int(values.argmax()); gap=float(values[best]-values[1-best])
                if gap>=.05: winner=best
            else:
                values=costs[:,index]; best=int(values.argmin())
                if np.isfinite(values).all():
                    gap=float((values[1-best]-values[best])/(values.sum()+1e-8))
                    if gap>=.10: winner=best
        owners.append(winner); records.append(dict(proposed_slot=winner,margin=gap,
            scores=None if values is None else [float(v) if np.isfinite(v) else None for v in values],
            identity_verified=False,measurement_eligible=False))
    return owners,records


def infer_owners(people,points,features,past):
    seed=seeds(people); current=prototypes(features,seed); history,bridges=history_prototypes(current,past)
    maps={}; outputs={}; decisions={}
    for mode,proto,geometry in (('prototype_current',current,None),('geometry_current',current,True),
        ('graph_current',current,False),('prototype_history',history,None),('graph_history',history,False)):
        cost=None if geometry is None else graph_costs(features,people,seed,proto,geometry)
        owners,record=propose(points,features,proto,cost); decisions[mode]=record
        outputs[mode]=apply_proposal(points,owners,False)
        if cost is not None: maps[mode]=cost
        if mode=='graph_history': outputs['graph_history_selective']=apply_proposal(points,owners,True)
    outputs['input_slot']=[dict(p) for p in points]
    return dict(methods={name:outputs[name] for name in METHODS},decisions=decisions,seeds=seed,history_bridges=bridges),maps
