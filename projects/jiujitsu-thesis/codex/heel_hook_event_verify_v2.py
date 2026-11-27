"""Verify event-input provenance and absence of fabricated semantic detections."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha
from heel_hook_event_candidates_v2 import analysis_status,proposals


def verify(output,root):
    receipt=read(output/'receipt.json')
    for relative,digest in receipt['files'].items():
        file=(output/relative).resolve()
        if not file.is_relative_to(output.resolve()) or sha(file)!=digest:raise ValueError('Artifact changed '+relative)
    for name,digest in receipt['code_hashes'].items():
        if sha(output/'code'/name)!=digest or sha(Path(__file__).with_name(name))!=digest:raise ValueError('Input producer code mismatch')
    rows=read(output/'rgb_index.json');pose=read(output/'pose_index.json');windows=read(output/'windows.json')
    protocol=read(output/'protocol_snapshot.json');summary=read(output/'summary.json')
    packet=read(output/'source_packet_snapshot.json')
    if sha(output/'protocol_snapshot.json')!=receipt['protocol_sha256']:raise ValueError('Protocol changed')
    if sha(output/'context.mp4')!=packet['context_sha256']:raise ValueError('Context changed')
    if len(rows)!=packet['source_last_frame']-packet['source_first_frame']+1:raise ValueError('Incomplete native inputs')
    if any(b['time_s']<=a['time_s'] for a,b in zip(rows,rows[1:])):raise ValueError('Nonmonotone RGB PTS')
    pose_by_key={p['key']:p for p in pose}
    for row in rows:
        if row['event_label'] is not None or row['motion_is_tap'] is not False:raise ValueError('Fabricated frame labels')
        if row['pose_reference'] is not None:
            p=pose_by_key[row['pose_reference']]
            if not 0<=row['time_s']-p['time_s']<=protocol['pose_cache_max_age_s']+1e-8:raise ValueError('Future or stale pose')
        elif row['pose_age_s'] is not None:raise ValueError('Missing pose with fabricated age')
        if row['rgb_available'] is not True:raise ValueError('RGB discarded because pose missing')
    for w in windows:
        if w['event_labels'] is not None or len(w['native_indices'])!=32:raise ValueError('Window contract')
        if w['pose_missing_mask']!=[rows[i]['pose_reference'] is None for i in w['native_indices']]:raise ValueError('Missingness changed')
    base=root/'data/derived/two_athlete/heel_setup_pair_expansion_v1'
    samples=[r for r in read(base/'heel_setup_pair_comparison_v1/samples.json') if r['clip']=='tonon_reviewed']
    duration=read(base/'heel_setup_pair_tonon_positive_plan_v1/packet.json')['duration_s']
    predicted=proposals(samples,duration,protocol['candidate_max_gap_s'])
    for candidate in predicted:
        candidate['source_start_s']=packet['source_start_s']+candidate['start_s']
        candidate['source_end_s']=packet['source_start_s']+candidate['end_s']
    if analysis_status(predicted,protocol)!=read(output/'automatic_analysis.json'):raise ValueError('Proposal replay mismatch')
    if summary['native_rgb_frames']!=len(rows) or summary['frames_without_pose']!=sum(r['pose_reference'] is None for r in rows):raise ValueError('Summary mismatch')
    print('Verified',len(rows),'native RGB frames;',len(predicted),'non-GT proposals; semantic events 0')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));a=p.parse_args();verify(a.output,a.root)
