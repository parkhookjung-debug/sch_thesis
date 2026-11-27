"""Bundle a server-free review page; public payload excludes predictions/source titles."""
import argparse
import json
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked


def bundle(phase, output_name='review_v2'):
    stage = Path(__file__).resolve().parent
    raw_packet = phase / 'packet'
    if output_name not in ('review', 'review_v2'):
        raise ValueError('Known versioned bundle name required')
    packet = phase / output_name
    packet.mkdir(parents=True, exist_ok=True)
    data = read(raw_packet / 'blind_packet.json')
    copy_checked(raw_packet / 'blind_packet.json', packet / 'blind_packet.json')
    for path in sorted((raw_packet / 'media').rglob('*')):
        if path.is_file():
            copy_checked(path, packet / path.relative_to(raw_packet))
    for clip in data['clips']:
        if set(clip) != {'id','duration_s','average_fps','video','poster'}:
            raise ValueError('Unexpected public fields, do not reveal model/source cues')
    for name in ('index.html','app.js','style.css'):
        copy_checked(stage / 'heel_event_reference_app_v4' / name, packet / name)
    copy_checked(stage / 'heel_setup_interval_app/lucide.js', packet / 'lucide.js')
    path = packet / 'packet.js'
    content = ('globalThis.REVIEW_PACKET=' + json.dumps(data,ensure_ascii=True,allow_nan=False) + ';\n').encode('utf-8')
    if path.exists() and path.read_bytes() != content:
        raise ValueError('Public packet changed')
    if not path.exists():
        path.write_bytes(content)
    write(phase / (output_name + '_bundle_receipt.json'), dict(files={str(p.relative_to(packet)):sha(p) for p in sorted(packet.rglob('*')) if p.is_file()},
          no_server_required=True, no_ai_answers_prepopulated=True, credentials_independently_verified=False,
          reviewer_local_storage_is_not_secure_identity_isolation=True, independent_ground_truth=False,
          code_sha256=sha(Path(__file__))))
    print('Offline raw-video review page ready; no localhost dependency, no prefilled answers')


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True)
    parser.add_argument('--output-name',choices=('review','review_v2'),default='review_v2')
    args=parser.parse_args();bundle(args.phase,args.output_name)
