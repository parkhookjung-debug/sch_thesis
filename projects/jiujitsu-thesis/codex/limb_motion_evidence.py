"""Inspect reproducible changed and failed frames without model execution."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from recovery_probe import read, digest, atomic_json
from upper_sequence_experiment import verify_files

SELECTION = (
    ('gym_seated', 1220, 'Candidate count 2 -> 3. Extra chain is NOT independently validated.'),
    ('gym_seated', 1259, 'Candidate count 2 -> 3. Hip attachment remains visually questionable.'),
    ('gym_inverted', 11951, 'Candidate count 3 -> 2. Removed hypothesis is NOT proven erroneous.'),
    ('competition_merged', 3756, '0 -> 0 chains. Referee/merged-athlete separation still fails.'),
)


def run(a):
    source = a.root/'data/derived/two_athlete/limb_parts_ablation_v1'
    cp = read(source/'checkpoint.json'); verify_files(source, cp['files'])
    a.output.mkdir(parents=True, exist_ok=True)
    metadata = []
    for clip, frame, note in SELECTION:
        records = read(source/(clip+'.json'))['records']
        index = next(i for i, r in enumerate(records) if r['frame'] == frame)
        page, row = divmod(index, 7); sheetpath = source/f'{clip}_{page+1}.jpg'
        with Image.open(sheetpath) as sheet:
            panel = sheet.crop((0, row*416, 1920, (row+1)*416))
        image = Image.new('RGB', (1920, 454), 'white'); image.paste(panel, (0, 0))
        draw = ImageDraw.Draw(image); draw.text((8, 424), note, fill='black')
        draw.text((8, 438), 'Developer visual inspection only. No expert reference / clinical validation.', fill='black')
        name = f'{clip}_{frame}.png'; image.save(a.output/name)
        metadata.append(dict(clip=clip, frame=frame, source_sheet=str(sheetpath), source_sha256=digest(sheetpath),
                             output=name, output_sha256=digest(a.output/name), developer_observation=note,
                             independent_reference=False, accuracy=None))
    atomic_json(a.output/'visual_review.json', dict(selected=metadata, code_sha256=digest(Path(__file__)),
                  complete_parts_contact_sheets_inspected=12, observations=84,
                  interpretation='Added or removed chains are not automatically improvements. Body parsing can also hallucinate parts.'))
    print('Four counterbalanced evidence frames saved; no inference.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','output'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
