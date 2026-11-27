"""Reproduce adapters using the single-thread CPU profile used during fitting."""
import argparse
from pathlib import Path


def replay(root,out):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from heel_guarded_residual_v47 import run
    run(root,out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();replay(a.root,a.output)
