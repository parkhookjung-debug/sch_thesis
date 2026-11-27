"""Decode sampled frames for file-health and visual triage, not human truth."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from heel_setup_geometry_probe_v1 import read, sha, write


def run():
    base = Path('output/heel_source_search_v49'); source = base/'gated_acquisition/sources'
    out = base/'combined/health'; out.mkdir(parents=True, exist_ok=True)
    ffmpeg = Path('D:/Assign/JIUJITSU/tools/ffmpeg/bin/ffmpeg.exe')
    records = []; samples = []; font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 15)
    for receipt in sorted(source.glob('*/receipt.json')):
        folder = receipt.parent; r = read(receipt); video = folder/'source.mp4'
        if sha(video) != r['source_sha256']: raise ValueError('Acquired video changed')
        probe = read(folder/'probe.json'); duration = float(probe['format']['duration']); pictures = []
        times = [duration*f for f in (.2, .5, .8)]
        for time in times:
            cmd = [str(ffmpeg), '-v', 'error', '-threads', '2', '-ss', str(time), '-i', str(video),
                '-frames:v', '1', '-vf', 'scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2',
                '-an', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            if result.returncode or len(result.stdout) != 320*180*3: raise ValueError('Sample decode failed: '+r['video_id'])
            pictures.append(Image.fromarray(np.frombuffer(result.stdout, np.uint8).reshape(180, 320, 3)))
        record = dict(video_id=r['video_id'], source_sha256=r['source_sha256'],
            duration_s=duration, sampled_seek_times_s=times, decoded_samples=3,
            sample_seeks_are_not_native_annotation_clock=True, scene_verified=False,
            single_camera_verified=False, two_athletes_verified=False, human_truth=False)
        records.append(record); samples.append((record, pictures))
    for offset in range(0, len(samples), 4):
        group = samples[offset:offset+4]; sheet = Image.new('RGB', (960, 35+220*len(group)), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), 'Source sample check | approximate seeks | NOT human labels', font=font, fill='black')
        for row, (record, pictures) in enumerate(group):
            top = 42+220*row
            draw.text((8, top), record['video_id']+f" | duration {record['duration_s']:.1f}s", font=font, fill='black')
            for col, pic in enumerate(pictures):
                sheet.paste(pic, (320*col, top+24))
        path = out/f'page_{offset//4+1:02d}.png'
        if path.exists():
            with Image.open(path) as old:
                if not np.array_equal(np.asarray(old), np.asarray(sheet)): raise ValueError('Health sheet changed')
        else: sheet.save(path)
    write(out/'receipt.json', dict(sources=records, checked_files=len(records), decoded_samples=3*len(records),
        total_duration_s=sum(r['duration_s'] for r in records), human_labels=0, optimizer_steps=0,
        source_stream_hashes_preserved=True, decode_check_is_not_scene_validation=True,
        sheets={p.name: sha(p) for p in out.glob('page_*.png')}, code_sha256=sha(Path(__file__))))
    print(dict(checked_files=len(records), decoded_samples=3*len(records), human_labels=0), flush=True)


if __name__ == '__main__': run()
