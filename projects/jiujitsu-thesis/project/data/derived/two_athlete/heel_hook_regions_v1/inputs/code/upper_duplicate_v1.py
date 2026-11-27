"""Conservative upper-anchor duplicate suppression; never force exactly two."""
import numpy as np

SETTINGS = dict(upper_indices=[0,5,6],score_threshold=.3,minimum_common=2,
    max_mean_distance_px=4.,max_any_distance_px=6.,
    rank='descending detector score, original index tie break',
    keep_original_row_order=True,units='640x360 pixels',force_two=False,
    adaptation_scope='development iteration after inspecting new_002 duplicate; not untouched test')


def upper(person):
    xy=np.asarray(person['xy'],float);score=np.asarray(person['scores'],float)
    if xy.shape!=(17,2) or score.shape!=(17,) or not np.isfinite(float(person['detector_score'])):
        raise ValueError('Malformed detector person')
    use=np.isfinite(xy).all(1)&np.isfinite(score)&(score>=SETTINGS['score_threshold'])
    use &= (xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<360)
    return xy,use


def suppress(people):
    prepared=[upper(p) for p in people]
    order=sorted(range(len(people)),key=lambda i:(-float(people[i]['detector_score']),i))
    kept=[];removed=[]
    for i in order:
        xy,valid=prepared[i];duplicate=None
        for j in kept:
            other,other_valid=prepared[j]
            common=[k for k in SETTINGS['upper_indices'] if valid[k] and other_valid[k]]
            if len(common)<SETTINGS['minimum_common']:continue
            distances=np.linalg.norm(xy[common]-other[common],axis=1)
            if distances.mean()<=SETTINGS['max_mean_distance_px'] and distances.max()<=SETTINGS['max_any_distance_px']:
                duplicate=dict(removed_index=i,kept_index=j,common_indices=common,
                    mean_distance_px=float(distances.mean()),max_distance_px=float(distances.max()),
                    reason='near-identical named upper anchors; not proof of duplicate physical person')
                break
        if duplicate is None:kept.append(i)
        else:removed.append(duplicate)
    kept.sort()
    return dict(kept_indices=kept,removed=removed,candidates=[people[i] for i in kept],
                identity_verified=False,force_two=False)
