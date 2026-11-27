"""Recompute grouping contracts and compare resumed/direct artifacts."""
import argparse
from collections import Counter
from pathlib import Path
import sys

from PIL import Image
from upper_hypothesis_groups import group_candidates, observation, compatibility


def run(args):
    sys.path.insert(0, str(args.root/'tools/two_athlete'))
    from recovery_probe import read, digest, atomic_json
    cp = read(args.result/'checkpoint.json')
    direct = read(args.direct/'checkpoint.json') if args.direct else None
    if cp['status'] != 'complete' or (direct is not None and direct != cp):
        raise ValueError('Incomplete or direct/resumed checkpoint mismatch')
    for name, sha in cp['files'].items():
        if digest(args.result/name) != sha or (direct is not None and digest(args.direct/name) != sha):
            raise ValueError('Changed or nondeterministic result')
    source = args.root/'data/derived/two_athlete/environment_pose_v1/rtmo'
    if digest(source/'checkpoint.json') != cp['provenance']['source_checkpoint_sha256']:
        raise ValueError('Source checkpoint differs')
    for name, sha in read(source/'checkpoint.json')['files'].items():
        if digest(source/name) != sha:
            raise ValueError('Source artifact differs')
    per_video, representative_exact, coordinate_exact, complete_checks = {}, 0, 0, 0
    for i in cp['completed']:
        row = read(args.result/f'case_{i:03d}.json')
        src = read(source/f'case_{i:03d}.json')
        if digest(source/f'case_{i:03d}.json') != row['source_record_sha256']:
            raise ValueError('Source record differs')
        t, people = row['task'], src['candidates']
        if digest(Path(t['image'])) != t['image_sha256']:
            raise ValueError('Raw image differs')
        for key, require_lower in [('control',True),('proposed',False)]:
            result = row[key]
            if result != group_candidates(people,t['width'],t['height'],require_lower):
                raise ValueError('Recompute mismatch')
            members = [m for g in result['groups'] for m in g['source_indices']]
            if sorted(members) != list(range(len(people))):
                raise ValueError('Lost or duplicated source candidate')
            if result['selected_athlete_pair'] is not None or result['accuracy'] is not None:
                raise ValueError('Unapproved identity/accuracy')
            for g in result['groups']:
                if g['representative_xy'] != people[g['representative']]['xy']:
                    raise ValueError('Synthetic representative coordinates')
                representative_exact += 1
                for a in g['source_indices']:
                    for b in g['source_indices']:
                        if a < b:
                            if not compatibility(observation(people[a],t['width'],t['height']),
                                observation(people[b],t['width'],t['height']),require_lower)['compatible']:
                                raise ValueError('Chained incompatible merge')
                            complete_checks += 1
                for e in g['lower']:
                    if e['measurement_eligible']:
                        raise ValueError('Unapproved measurement')
                    for hypothesis in e['hypotheses']:
                        if hypothesis['xy'] != people[hypothesis['source_index']]['xy'][e['joint']]:
                            raise ValueError('Synthetic lower coordinates')
                        coordinate_exact += 1
        entry = per_video.setdefault(t['video_id'],dict(frames=[],raw=[],control=[],upper=[],conflicts=[]))
        entry['frames'].append(t['frame'])
        entry['raw'].append(row['proposed']['raw_count'])
        entry['control'].append(row['control']['group_count'])
        entry['upper'].append(row['proposed']['group_count'])
        entry['conflicts'].append(sum(e['status']=='conflicting_hypotheses' for g in row['proposed']['groups'] for e in g['lower']))
    files = {}
    for slot, (vid, entry) in enumerate(per_video.items()):
        indices = [i for i in cp['completed'] if read(args.result/f'case_{i:03d}.json')['task']['video_id']==vid]
        pictures = [Image.open(args.result/f'case_{i:03d}.jpg').convert('RGB') for i in indices]
        sheet=Image.new('RGB',(1800,sum(p.height for p in pictures)),'white')
        y=0
        for picture in pictures:
            sheet.paste(picture,(0,y))
            y+=picture.height
        name=f'sheet_{slot:02d}.jpg'
        sheet.save(args.output/name,quality=95)
        files[name]=digest(args.output/name)
    audit=dict(result_checkpoint_sha256=digest(args.result/'checkpoint.json'),
        exact_direct_resume=direct is not None, files=files, by_video=per_video,
        representative_coordinate_checks=representative_exact, lower_coordinate_checks=coordinate_exact,
        complete_link_pair_checks=complete_checks, registered_result_files=len(cp['files']),
        new_inference=0,accuracy=None)
    atomic_json(args.output/'audit.json',audit)
    print(audit,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','result','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--direct',type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args)
