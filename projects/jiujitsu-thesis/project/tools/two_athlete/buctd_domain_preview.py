"""Generate honest two-column before/after figures without editing predictions."""
import argparse
from pathlib import Path
import cv2
from recovery_probe import read,digest,atomic_json
from buctd_audit import review_image
from two_only_refine import load_packet,image


def run(args):
    packet=load_packet(args.source,args.root)
    manifest=read(args.results/'report_manifest.json')
    for index in (2,23):
        name=f'evaluation_{index:03d}.json'
        if digest(args.results/name)!=manifest['files'][name]:
            raise ValueError('Changed output cannot be previewed')
        row=read(args.results/name)
        predictions={'Before: frozen preNet':row['conditions']['frozen_prenet'],
                     'After: weak ownership':row['conditions']['weak_ownership']}
        review_image(cv2.cvtColor(image(packet['tasks'][index]),cv2.COLOR_BGR2RGB),packet['tasks'][index],predictions).save(
            args.output/f'before_after_{index:03d}.jpg',quality=95)
    atomic_json(args.output/'manifest.json',dict(code_sha256=digest(Path(__file__)),
        source_report_sha256=digest(args.results/'report_manifest.json'),
        files={p.name:digest(p) for p in args.output.glob('before_after_*.jpg')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--source',type=Path,default=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/two_only_refine_v1'))
    p.add_argument('--results',type=Path,default=Path('output/buctd_domain_v2'))
    p.add_argument('--output',type=Path,default=Path('output/buctd_domain_preview_v1'))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args)
