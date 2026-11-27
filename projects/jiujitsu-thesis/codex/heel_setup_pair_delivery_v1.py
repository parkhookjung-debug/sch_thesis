"""Freeze read-only UI QA and the compatible sampled-pose preview."""
from pathlib import Path
from urllib.request import Request,urlopen
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_pair_experiment_v1 import protected
from small_expert_review_install_v1 import copy_checked


if __name__=='__main__':
    stage=Path(__file__).parent;root=Path('D:/Assign/JIUJITSU')
    output=root/'data/derived/two_athlete/heel_setup_pair_expansion_v1'
    frozen=read(output/'heel_setup_pair_comparison_v1/frozen_plan.json')
    if protected()!=frozen['protected_before']:raise ValueError('Prior protected file changed')
    files={}
    for folder in ('heel_setup_pair_guard_live_qa_v1','heel_setup_pair_polaris_live_qa_v1'):
        for file in (stage/'output'/folder).iterdir():
            if file.is_file():
                target=output/'browser_qa'/folder/file.name
                copy_checked(file,target);files[str(target.relative_to(output))]=sha(target)
    src=stage/'output/heel_setup_pair_preview_v2/comparison_h264.mp4'
    dst=output/'heel_setup_pair_preview_v2/comparison_h264.mp4'
    copy_checked(src,dst);files[str(dst.relative_to(output))]=sha(dst)
    before=read(output/'install_receipt.json')['new_store_heads'];states={}
    for store,heads in before.items():
        folder=root/'data/annotations'/store;state=read(folder/'server_state.json')
        for slot,digest in heads.items():
            if sha(folder/f'reviewer_{slot}/head.json')!=digest:raise ValueError('New review edited during QA')
            token=state['urls'][slot].split('#access=')[1]
            req=Request(f"http://127.0.0.1:{state['port']}/api/session",headers={'X-Review-Slot':slot,'X-Review-Access':token})
            with urlopen(req,timeout=3) as response:
                if response.status!=200:raise ValueError('Session not ready')
        states[store]=dict(port=state['port'],store_id=state['store_id'],heads_unchanged=heads)
    write(output/'delivery_receipt.json',dict(status='ready_for_raw_review',files=files,stores=states,
          production_answers_written_by_agent=0,protected_unchanged=protected(),
          preview_codec='h264',preview_duration_s=10.12,preview_native_tracking=False,
          mobile_and_desktop_checked=True,clinical_warning=None))
    print('Both new raw review servers ready; no expert answers written')
