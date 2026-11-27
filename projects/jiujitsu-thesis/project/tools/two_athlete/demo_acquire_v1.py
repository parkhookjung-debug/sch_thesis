"""Bounded acquisition of licensed class footage for source-held-out diagnostics."""
import argparse
import hashlib
import urllib.request
from pathlib import Path
import cv2
from PIL import Image, ImageDraw
from recovery_probe import atomic_json, digest

URL = 'https://upload.wikimedia.org/wikipedia/commons/7/75/Brazilian_Jiu-Jitsu_Demonstration.ogv'
PAGE = 'https://commons.wikimedia.org/wiki/File:Brazilian_Jiu-Jitsu_Demonstration.ogv'
BYTES = 6868513
SHA1 = '2d2885ee98ae1acf3b84fa62fd00f73095c9fbdf'
TIMES = [4., 10., 16., 22., 28., 34., 40., 46.]


def acquire(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'Brazilian_Jiu-Jitsu_Demonstration.ogv'
    if not path.exists():
        request = urllib.request.Request(URL, headers={'User-Agent': 'BJJResearchPilot/1.0 (licensed academic source acquisition)'})
        temporary = folder/'download.partial'
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open('xb') as output:
            count = 0
            while block := response.read(65536):
                count += len(block)
                if count > BYTES:
                    raise ValueError('Download exceeds published byte budget')
                output.write(block)
        if count != BYTES or hashlib.sha1(temporary.read_bytes()).hexdigest() != SHA1:
            raise ValueError('Published source checksum mismatch')
        temporary.rename(path)
    if path.stat().st_size != BYTES or hashlib.sha1(path.read_bytes()).hexdigest() != SHA1:
        raise ValueError('Changed licensed source')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Local decoder cannot open licensed OGV')
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows = []
    canvas = Image.new('RGB', (1280, 4*390), 'white')
    for i, seconds in enumerate(TIMES):
        frame = round(seconds*fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f'Cannot decode source frame {frame}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb).resize((640, 360), Image.Resampling.BILINEAR)
        name = f'frame_{frame:06d}.png'
        im.save(folder/name)
        rows.append(dict(file=name, frame=frame, requested_seconds=seconds,
                         nominal_seconds=frame/fps, sha256=digest(folder/name)))
        x, y = i % 2 * 640, i//2 * 390
        canvas.paste(im, (x, y+30))
        ImageDraw.Draw(canvas).text((x+8, y+8), f'{seconds}s | frame {frame} | RAW', fill='black')
    metadata = dict(fps=fps, frame_count=cap.get(cv2.CAP_PROP_FRAME_COUNT),
                    width=cap.get(cv2.CAP_PROP_FRAME_WIDTH), height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    canvas.save(folder/'screen.jpg', quality=95)
    atomic_json(folder/'intake.json', dict(source_page=PAGE, media_url=URL,
        author='Ahbeall', title='Brazilian Jiu-Jitsu Demonstration', date='2015-05-04',
        license='CC BY-SA 4.0', license_url='https://creativecommons.org/licenses/by-sa/4.0/',
        changes='Temporal sampling and 640x360 resizing; no original modification',
        media_file=path.name, media_bytes=BYTES, published_sha1=SHA1, media_sha256=digest(path),
        metadata=metadata, rows=rows, split='source_held_out_development_only',
        used_for_optimizer=False, independent_ground_truth=False,
        verified_new_athlete_groups=0, purpose='Training-method transfer diagnosis, not injury validation'))
    print('Licensed video verified, eight scheduled raw frames decoded, optimizer exposure zero')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('output/demo_intake_v1'))
    acquire(parser.parse_args().output)
