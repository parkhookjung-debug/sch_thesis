"""Native-PTS contact sheets for developer weak-label observations, not GT."""
import argparse
import bisect
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_intake_v1 import VIDEOS

ROOT = Path('D:/Assign/JIUJITSU')
FFMPEG = ROOT / 'tools/ffmpeg/bin/ffmpeg.exe'


def decode(source, indices):
    indices = sorted(set(indices))
    select = '+'.join(f'eq(n,{i})' for i in indices)
    filters = f"select='{select}',scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2"
    result = subprocess.run([str(FFMPEG), '-v', 'error', '-threads', '2', '-i', str(source),
                             '-vf', filters, '-fps_mode', 'passthrough', '-an', '-pix_fmt', 'rgb24',
                             '-f', 'rawvideo', 'pipe:1'], capture_output=True, timeout=120)
    if result.returncode or len(result.stdout) != len(indices) * 640 * 360 * 3:
        raise ValueError('Native selected frame decode failed: ' + result.stderr.decode('utf-8', errors='replace')[-500:])
    arrays = np.frombuffer(result.stdout, np.uint8).reshape(len(indices), 360, 640, 3)
    return {i: a for i, a in zip(indices, arrays)}


def screen(intake, output, dense_video=None, start=0, end=None, step=2.):
    sys.path.insert(0, str(ROOT))
    from bjj_pilot.media import extract_timestamps
    if output.exists():
        raise ValueError('New screening output required')
    output.mkdir(parents=True)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 16)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 20)
    for ident in ((dense_video,) if dense_video else VIDEOS):
        folder = output / ident
        folder.mkdir()
        source = intake / ident / 'source.mp4'
        timing = extract_timestamps(source, str(ROOT / 'tools/ffmpeg/bin/ffprobe.exe'))
        if timing['status'] != 'ok' or timing['sha256'] != read(intake / ident / 'receipt.json')['source_sha256']:
            raise ValueError('Source timing/hash mismatch')
        timing.pop('path')
        write(folder / 'timestamps.json', timing)
        times = [f['source_local_s'] for f in timing['frames']]
        requested = np.arange(start, min(end if end is not None else timing['source_end_s'], timing['source_end_s']), step)
        indices = sorted(set(max(0, bisect.bisect_right(times, float(t) + 1e-8) - 1) for t in requested))
        arrays = decode(source, indices)
        references = []
        for group in range(0, len(indices), 12):
            canvas = Image.new('RGB', (1280, 720), '#ffffff')
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 12), f'{ident}: native RGB screening, not independent event labels', font=title, fill='#222222')
            for offset, index in enumerate(indices[group:group + 12]):
                x, y = offset % 4 * 320, 76 + offset // 4 * 208
                draw.text((x + 8, y - 23), f'{times[index]:.3f}s | frame {index}', font=font, fill='#555555')
                canvas.paste(Image.fromarray(arrays[index]).resize((320, 180)), (x, y))
            name = f'sheet_{group // 12:02d}.png'
            canvas.save(folder / name)
            references.append(dict(file=name, frames=[dict(index=i, source_local_s=times[i]) for i in indices[group:group + 12]], sha256=sha(folder / name)))
        write(folder / 'receipt.json', dict(sheets=references, timestamp_sha256=sha(folder / 'timestamps.json'),
              source_sha256=sha(source), frame_selection='past native frame at scheduled screen times',
              developer_observations_not_expert_GT=True, model_predictions_used=False))
        print(ident + ': raw samples ' + str(len(indices)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--intake', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video')
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float)
    parser.add_argument('--step', type=float, default=2)
    args = parser.parse_args()
    screen(args.intake, args.output, args.video, args.start, args.end, args.step)
