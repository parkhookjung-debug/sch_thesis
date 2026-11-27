"""Developer raw-photo scene observations frozen before pose inference."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write

OBSERVATIONS = {
    '000000438304': (False, 'Printed advertisement with depicted tennis players, not a direct camera scene.'),
    '000000163118': (True, 'Two visible players reaching for a disc; overlapping boxes, no other visible person.'),
    '000000032887': (True, 'Two visible hikers, separated, background person smaller.'),
    '000000111207': (False, 'Photo collage of separate skateboard moments, not a single camera instant.'),
    '000000122217': (True, 'Two visible skateboarders on road, small subjects, dark scene.'),
    '000000158945': (True, 'Two visible people beside an elephant; one partly occluded, not human-human contact.'),
    '000000203864': (True, 'Two visible tennis players at different depths.'),
    '000000278705': (True, 'Two visible skateboarders outside; structural foreground occluders.'),
}


def screen(output):
    if (output/'inference_plan.json').exists():
        raise ValueError('Do not revise raw scene screen after inference')
    packet=read(output/'packet.json')
    if set(OBSERVATIONS) != {r['key'] for r in packet['rows']}:
        raise ValueError('Screen observations do not cover predetermined selection')
    for row in packet['rows']:
        if sha(output/row['image']) != row['image_sha256']:
            raise ValueError('Screened photo changed')
    write(output/'scene_screen.json',dict(schema='lower-aux-scene-v25',
        packet_sha256=sha(output/'packet.json'), screened_before_inference=True,
        scene_observer='developer_visual_inspection_not_expert_joint_GT',
        viewed='raw_screen.png and original 158945 photo', no_model_output_used=True,
        replace_excluded=False, rows=[dict(key=k,two_visible_people=v[0],note=v[1]) for k,v in OBSERVATIONS.items()]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    screen(p.parse_args().output)
