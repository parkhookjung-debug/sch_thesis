"""v79 annotation packets: v77 packet frames/manifest copied unchanged, v79-schema (hips added) review files."""
import json
from pathlib import Path
import shutil

from heel_setup_geometry_probe_v1 import sha, write
from landmark_review_v79 import blank_review, validate_review

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
SRC = BASE/'eval_keyframes_v77/packets'
DST = BASE/'eval_keyframes_v79/packets'

for src in sorted(p for p in SRC.iterdir() if (p/'manifest.json').exists()):
    out = DST/src.name
    if (out/'manifest.json').exists(): continue
    (out/'frames').mkdir(parents=True, exist_ok=True)
    for f in (src/'frames').glob('*.png'): shutil.copy2(f, out/'frames'/f.name)
    shutil.copy2(src/'manifest.json', out/'manifest.json')
    if (src/'second_annotator_v78.json').exists(): shutil.copy2(src/'second_annotator_v78.json', out/'second_annotator_v78.json')
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    review = blank_review(manifest)
    for name in ('review_template.json', 'reviewer_1.json', 'reviewer_2.json'): write(out/name, review)
    validate_review(review, manifest)
    write(out/'packet_v79.json', dict(copied_from=str(src), manifest_sha256=sha(out/'manifest.json'), schema='eval-annotation-v79',
                                      ui='tools/two_athlete/review_app_v79', video_path=manifest['video_path'],
                                      second_annotator=(out/'second_annotator_v78.json').exists()))
    print(src.name, (out/'second_annotator_v78.json').exists())
