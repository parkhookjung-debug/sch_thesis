"""Feature contracts and conservative pose alignment; not an event classifier."""
import re
import numpy as np
from upper_duplicate_v1 import suppress,upper

ARMS=('official_center','full_scene','full_scene_time_shuffled')
SETTINGS=dict(frames_per_window=16,native_frame_step=2,window_native_frames=32,
              permutation_seed=20261005,feature_size=512,pose_score_min=.3,
              pose_generation_policy='mask whole pose sequence when local generation changes',
              missing_pose_fallback='RGB kept; zero placeholders accompanied by explicit mask',
              event_model_trained=False,training_steps=0)


def selected_indices(window):
    indices=window['native_indices']
    if len(indices)!=32 or any(type(i) is not int or i<0 for i in indices) or indices!=list(range(indices[0],indices[0]+32)):
        raise ValueError('Contiguous 32-frame window required')
    if window['event_labels'] is not None:raise ValueError('Unlabeled diagnostic inputs required')
    return indices[::2]


def permutation():
    return np.random.default_rng(SETTINGS['permutation_seed']).permutation(16).tolist()


def cosine_distance(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid features')
    norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    if np.any(norm<=1e-12):raise ValueError('Zero feature vector')
    return np.clip(1-(a*b).sum(-1)/norm,0,2)


def l2_features(array):
    array=np.asarray(array,np.float32)
    if array.ndim!=2 or not np.isfinite(array).all():raise ValueError('Invalid feature matrix')
    norm=np.linalg.norm(array,axis=1,keepdims=True)
    if np.any(norm<=1e-12):raise ValueError('Zero feature vector')
    return array/norm


def official_crop_bounds(width=640,height=360):
    # The installed official transform resizes to H=128,W=171 then center-crops 112.
    left,top=int(round((171-112)/2)),int(round((128-112)/2))
    return (left*width/171,top*height/128,(left+112)*width/171,(top+112)*height/128)


def pose_window(window,rgb_index,cache,associations):
    indices=selected_indices(window)
    sequence=np.zeros((16,2,17,3),np.float32);mask=np.zeros((16,2,17),bool)
    generations=set();cached_frames=0;available_frames=0;outside=0;lower_total=0
    bounds=official_crop_bounds()
    for offset,index in enumerate(indices):
        rgb=rgb_index[index];key=rgb['pose_reference']
        if key is None:continue
        cached_frames+=1;assoc=associations[key]
        if assoc['status']!='geometry_only_unverified':continue
        result=suppress(cache[key]['people']);order=assoc['detection_order']
        if len(result['candidates'])!=2 or sorted(order)!=[0,1] or not assoc['rows']:raise ValueError('Invalid pair association')
        generation=assoc['rows'][0]['actor_track'].split(':')[0]
        if not re.fullmatch(r'g\d+',generation):raise ValueError('Invalid local generation')
        generations.add(generation);available_frames+=1
        for slot,candidate_index in enumerate(order):
            person=result['candidates'][candidate_index];xy,valid=upper(person)
            scores=np.asarray(person['scores'],float)
            sequence[offset,slot,:,0]=np.where(valid,xy[:,0]/640,0)
            sequence[offset,slot,:,1]=np.where(valid,xy[:,1]/360,0)
            sequence[offset,slot,:,2]=np.where(valid,np.clip(scores,0,1),0)
            mask[offset,slot]=valid
            for joint in (11,12,13,14,15,16):
                if valid[joint]:
                    lower_total+=1;x,y=xy[joint]
                    outside+=int(not(bounds[0]<=x<bounds[2] and bounds[1]<=y<bounds[3]))
    observed_before_reset=int(mask.sum());reset=len(generations)>1
    if reset:sequence.fill(0);mask.fill(False)
    count=mask.sum(0)
    means=(sequence*mask[:,:,:,None]).sum(0)/np.maximum(count[:,:,None],1)
    fraction=count/16
    # Coordinates of missing joints are neutral placeholders, not estimates.
    vector=np.concatenate((means.reshape(-1),fraction.reshape(-1),[bool(mask.any())])).astype(np.float32)
    return dict(sequence=sequence,mask=mask,vector=vector,
                quality=dict(cached_input_frames=cached_frames,associated_frames=available_frames,
                observed_joint_instances_before_generation_guard=observed_before_reset,
                observed_joint_instances_used=int(mask.sum()),generation_reset=reset,
                generations=sorted(generations),estimated_lower_joint_instances=lower_total,
                estimated_lower_joint_instances_outside_center_crop=outside,physical_identity_verified=False))
