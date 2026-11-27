"""Replay provenance checks without inference, training, or expert-head writes."""
import argparse
from pathlib import Path

from ai_video_labels import read, sha, write, validate, inside, reserve_against_eval


def audit(root, packet, seed_path):
    root, packet = Path(root), Path(packet)
    doc = read(packet/'annotations_ai.json')
    if doc['label_origin'] != 'AI_visual_approximation':
        raise ValueError('Audit original AI packet, not a revision')
    summary = validate(doc, packet)
    for relative, expected in read(packet/'manifest.json')['files'].items():
        if sha(inside(packet, relative)) != expected:
            raise ValueError('Changed packet file')
    seed = read(seed_path)
    if sha(seed_path) != doc['seed_sha256']:
        raise ValueError('Changed visually authored seed')
    frames = {f['id']:f for f in doc['frames']}
    checked = []
    for source in seed['sources']:
        receipt_path = inside(root, source['receipt'])
        receipt = read(receipt_path)
        # Intake source_path may refer to C staging. Verify the installed local copy.
        video = receipt_path.parent/'source.mp4'
        if sha(video) != receipt['source_sha256']:
            raise ValueError('Changed original video')
        for row in source['frames']:
            fid = f"{source['video_id']}_{row['index']:05d}"
            f = frames.pop(fid)
            sample = next(s for s in receipt['samples'] if s['source_frame_index'] == row['index'])
            raw = inside(receipt_path.parent, sample['file'])
            if sha(raw) != sample['sha256'] or sample['sha256'] != f['image_sha256'] or sha(receipt_path) != f['source_receipt_sha256']:
                raise ValueError('Changed original frame/intake receipt')
            if f['source_video_sha256'] != receipt['source_sha256'] or f['leakage_group'] != receipt['leakage_group']:
                raise ValueError('Changed source pool')
            for i, owner in enumerate(('A', 'B')):
                if f['athletes'][owner]['head'] != row['anchors'][2*i] or f['athletes'][owner]['torso'] != row['anchors'][2*i+1]:
                    raise ValueError('Changed AI upper region anchors')
            expected = [(o,k,[x,y],r,'visible' if o else 'owner_uncertain') for o,k,x,y,r in row['points']]
            expected += [(o,k,None,None,'withheld') for o,k in row['withheld']]
            actual = [(p['owner'],p['kind'],p['xy'],p['uncertainty_radius_px'],p['status']) for p in f['points']]
            if expected != actual:
                raise ValueError('Packet differs from visually authored AI seed')
            checked.append(fid)
    if frames:
        raise ValueError('Extra unscreened frames')
    old = read(root/'data/derived/two_athlete/two_only_refine_v1/packet.json')
    protected = old['protected']
    for relative, expected in protected.items():
        if sha(inside(root, relative)) != expected:
            raise ValueError('Changed original model or expert/user head')
    old_hashes = [t['image_sha256'] for t in old['tasks']]
    try:
        reserve_against_eval(doc, image_hashes=old_hashes)
    except ValueError:
        conflict_detected = True
    else:
        conflict_detected = False
    if not conflict_detected:
        raise ValueError('Expected development-pool overlap must be recorded')
    return dict(summary=summary, checked_frames=checked, raw_videos_verified=2,
                seed_and_packet_sha_verified=True, protected_originals_verified=len(protected),
                old_development_pool_overlap=True,
                old_videos_not_eligible_for_independent_eval=True,
                independent_athlete_groups_verified=False, new_video_downloads=0,
                optimizer_updates=0, model_inference_calls=0,
                independent_accuracy=None, risk_warning=None,
                annotations_sha256=sha(packet/'annotations_ai.json'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--packet',type=Path,required=True)
    ap.add_argument('--seed',type=Path,default=Path(__file__).with_name('ai_video_seed_v1.json'))
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():
        raise ValueError('Audit must not replace existing output')
    result=audit(args.root,args.packet,args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write(args.output,result)
    print(result)
