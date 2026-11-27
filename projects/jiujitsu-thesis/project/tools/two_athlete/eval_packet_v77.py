"""v77 annotation packets: copies of the v76 packets (frames + manifest unchanged) with v77-schema review files."""
import json
from pathlib import Path
import shutil

from heel_setup_geometry_probe_v1 import sha, write
from landmark_review_v77 import blank_review, validate_review

BASE = Path('D:/Assign/JIUJITSU/data/derived/two_athlete')
SRC = BASE/'eval_keyframes_v76/packets'
DST = BASE/'eval_keyframes_v77/packets'

for src in sorted(p for p in SRC.iterdir() if (p/'manifest.json').exists()):
    out = DST/src.name
    if (out/'manifest.json').exists(): continue
    (out/'frames').mkdir(parents=True, exist_ok=True)
    for f in (src/'frames').glob('*.png'): shutil.copy2(f, out/'frames'/f.name)
    shutil.copy2(src/'manifest.json', out/'manifest.json')
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    review = blank_review(manifest)
    for name in ('review_template.json', 'reviewer_1.json', 'reviewer_2.json'): write(out/name, review)
    validate_review(review, manifest)
    write(out/'packet_v77.json', dict(copied_from=str(src), manifest_sha256=sha(out/'manifest.json'),
                                      schema='eval-annotation-v77', ui='tools/two_athlete/review_app_v77',
                                      video_path=manifest['video_path']))
    print(src.name)
