"""Bounded official R3D-18 download; no deserialization or event classification."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import os

URL='https://download.pytorch.org/models/r3d_18-b3b3357e.pth'
PREFIX='b3b3357e'
MAX_BYTES=140*1024*1024


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def acquire(output):
    output.mkdir(parents=True,exist_ok=True)
    model=output/'r3d_18-b3b3357e.pth';receipt=output/'receipt.json'
    if receipt.exists():
        meta=json.loads(receipt.read_text(encoding='utf-8'))
        if meta['url']!=URL or sha(model)!=meta['sha256']:raise ValueError('Changed model cache')
        print('Verified existing official model',meta['sha256']);return
    if model.exists():raise ValueError('Unreceipted model; use a new output')
    temporary=output/'download.partial'
    if temporary.exists():raise ValueError('Partial prior download; use a new output')
    total=0
    with urlopen(URL,timeout=60) as response,temporary.open('xb') as stream:
        advertised=response.headers.get('Content-Length')
        if advertised and int(advertised)>MAX_BYTES:raise ValueError('Oversized model')
        while chunk:=response.read(1024*1024):
            total+=len(chunk)
            if total>MAX_BYTES:raise ValueError('Model byte budget exceeded')
            stream.write(chunk)
        stream.flush();os.fsync(stream.fileno())
    digest=sha(temporary)
    if not digest.startswith(PREFIX):raise ValueError('Official URL hash prefix mismatch')
    temporary.rename(model)
    meta=dict(url=URL,sha256=digest,bytes=total,published_filename_hash_prefix=PREFIX,
              full_digest_status='local receipt, not separately published full digest',
              model='torchvision R3D_18_Weights.KINETICS400_V1',scope='frozen RGB feature extraction, not BJJ event labels')
    receipt.write_text(json.dumps(meta,sort_keys=True),encoding='utf-8')
    print(json.dumps(meta))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();acquire(a.output)
