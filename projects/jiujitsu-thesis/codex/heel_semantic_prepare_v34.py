"""Bounded reuse of native clips and previously recorded AI proposals."""
import argparse
import bisect
from pathlib import Path
import subprocess
import sys

from PIL import Image
from heel_semantic_v34 import packet_id
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_decode_v2 import decode
from heel_sensitivity_v33 import REVISION


def proposal(intervals, start, duration):
    positive = [(max(0., r['start_s']-start), min(duration, r['end_s']-start))
                for r in intervals if r['state'] == 'positive']
    positive = [(a, b) for a, b in positive if a < b]
    bounds = sorted({0., duration, *(t for pair in positive for t in pair)})
    return [dict(id='draft_'+str(i), start_s=a, end_s=b,
        suggested_label='heel_control_visible' if any(x <= a and b <= y for x, y in positive) else 'unreviewed',
        verified=False, provenance='prior_AI_visual_estimate_not_new_model_output')
        for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]


def prepare(root, output):
    sys.path.insert(0, str(root))
    from bjj_pilot.media import extract_timestamps
    base = root/'data/derived/two_athlete'; old = base/'heel_interval_task_v26/packet'
    source_rows = read(base/'heel_comparison_v30/sources.json')
    human_path = root/'data/annotations/heel_interval_v26/reviewer_1/revisions'/(REVISION+'.json')
    if sha(human_path) != REVISION:
        raise ValueError('Frozen original review changed')
    previous = read(human_path)['review']; old_packet = read(old/'packet.json')
    weak_path = root/'tools/two_athlete/youtube_event_weak_labels_v2.json'
    weak = read(weak_path)
    target = output/'packet'
    if (target/'packet.json').exists(): raise ValueError('Packet already prepared')
    (target/'media').mkdir(parents=True); (target/'frames').mkdir()
    clips = []; frames = []; media = {}; sources = []; protected = {}
    def protect(path): protected[str(path)] = sha(path)
    for path in (human_path, old/'packet.json', base/'heel_comparison_v30/sources.json', weak_path): protect(path)
    for ident in ('case01', 'case03', 'case04'):
        c = next(c for c in old_packet['clips'] if c['id'] == ident)
        video = old/old_packet['media'][ident]['video']; poster = old/'frames'/(ident+'.png')
        if sha(video) != old_packet['media'][ident]['sha256']: raise ValueError('Old clip changed')
        protect(video); protect(poster)
        copy_checked(video, target/'media'/(ident+'.mp4')); copy_checked(poster, target/'frames'/(ident+'.png'))
        drafts = [dict(id='prior_'+str(i), start_s=s['start_s'], end_s=s['end_s'],
                       suggested_label=s['label'], verified=False,
                       provenance='previous_v26_human_label_needs_new_semantic_confirmation')
                  for i, s in enumerate(previous['clips'][ident]['segments'])]
        clips.append(dict(id=ident, duration_s=c['duration_s'], frame_times_s=c['frame_times_s'],
                          display_name='기존 영상 '+ident[-1], draft_segments=drafts))
        source = next(s for s in source_rows if s['id'] == ident)
        sources.append(dict(source, prior_human_revision=REVISION, independent_test=False))
        frames.append(dict(key=ident, image_sha256=sha(poster)))
        media[ident] = dict(video='media/'+ident+'.mp4', sha256=sha(video))
    intake = base/'youtube_event_diversity_v2/intake'
    for ident, key in (('edu01', 'sweep_first'), ('edu02', 'battle_first')):
        old_label = next(c for c in weak['clips'] if c['key'] == key)
        vid = old_label['video_id']; folder = intake/vid; video = folder/'source.mp4'
        receipt = read(folder/'receipt.json'); metadata = read(folder/'metadata.json')
        if sha(video) != receipt['source_sha256'] or sha(folder/'metadata.json') != receipt['metadata_sha256']:
            raise ValueError('Candidate intake changed')
        timestamp_path = base/'youtube_event_diversity_v2/screen'/vid/'timestamps.json'
        timing = read(timestamp_path)
        if timing['sha256'] != sha(video): raise ValueError('Source clock identity differs')
        for path in (video, folder/'metadata.json', folder/'receipt.json', timestamp_path): protect(path)
        times = [r['source_local_s'] for r in timing['frames']]
        a = bisect.bisect_left(times, old_label['start_s']-1e-8)
        b = bisect.bisect_left(times, old_label['end_s']-1e-8)
        if not 0 <= a < b < len(times): raise ValueError('Candidate range beyond source')
        start, end = times[a], times[b]; duration = end-start
        path = target/'media'/(ident+'.mp4')
        filters = f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2'
        result = subprocess.run([str(root/'tools/ffmpeg/bin/ffmpeg.exe'), '-v', 'error', '-threads', '2',
            '-i', str(video), '-vf', filters, '-an', '-fps_mode', 'passthrough', '-c:v', 'libx264',
            '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-n', str(path)],
            capture_output=True, timeout=180)
        if result.returncode: raise ValueError('Encoding failed: '+result.stderr.decode('utf-8', errors='replace')[-500:])
        encoded = extract_timestamps(path, str(root/'tools/ffmpeg/bin/ffprobe.exe'))
        local_times = [t-start for t in times[a:b]]
        if encoded['status'] != 'ok' or len(encoded['frames']) != len(local_times):
            raise ValueError('Encoded frame count differs')
        max_error = max(abs(t-r['source_local_s']) for t, r in zip(local_times, encoded['frames']))
        if max_error > .002: raise ValueError('Candidate clock drift')
        pixels = decode(video, [a+(b-a)//2]); poster = target/'frames'/(ident+'.png')
        Image.fromarray(pixels[a+(b-a)//2]).save(poster)
        clips.append(dict(id=ident, duration_s=duration, frame_times_s=local_times,
            display_name='교육 후보 '+ident[-1], draft_segments=proposal(old_label['intervals'], start, duration)))
        frames.append(dict(key=ident, image_sha256=sha(poster)))
        media[ident] = dict(video='media/'+ident+'.mp4', sha256=sha(path))
        sources.append(dict(id=ident, source_url=metadata['webpage_url'], author=metadata['channel'],
            title=metadata['title'], source_group=old_label['group'], source_sha256=sha(video),
            source_range=[start, end], native_start_index=a, native_end_index_exclusive=b,
            maximum_encoded_pts_error_s=max_error, rights='retained_publisher_CC_signal_not_chain_certification',
            previously_weak_training_candidate=True, independent_test=False, optimizer_approved=False))
    taxonomy = dict(heel_control_visible='observable heel-hook-shaped heel encirclement with leg control; not torque or injury',
        other_foot_control='observable hand/arm-foot control without confirmed heel-hook-shaped encirclement',
        entanglement='leg entanglement with no visible confirmed foot grip',
        other_or_none='other visible activity outside above states',
        unassessable='occlusion or insufficient detail; never a negative label',
        injury_prediction=False, title_is_ground_truth=False)
    packet = dict(schema='heel-semantic-packet-v34', clips=clips, frames=frames, media=media,
        taxonomy=taxonomy, purpose='development_annotation_not_independent_evaluation',
        model_assisted=True, independent_test=False, optimizer_approved=False)
    packet['packet_id'] = packet_id(packet); write(target/'packet.json', packet)
    write(output/'sources.json', sources)
    if any(sha(Path(p)) != h for p, h in protected.items()): raise ValueError('Old input changed')
    write(output/'provenance.json', dict(protected=protected, code_sha256=sha(Path(__file__)),
        source_group_count=len({s['source_group'] for s in sources}), independent_test=False,
        annotation_writes=0, new_model_calls=0, optimizer_steps=0, old_reference_preserved=True,
        weak_proposals_are_not_human_truth=True,
        selection='three previous positive-containing clips plus first demonstration per existing v33 candidate'))
    print(dict(clips=len(clips), seconds=sum(c['duration_s'] for c in clips),
               segments=sum(len(c['draft_segments']) for c in clips), human_confirmed=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args(); prepare(a.root, a.output)
