"""Evaluate exported human reviews only; absent reviews produce null, not accuracy."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_event_reference_v4 import agreement,descriptive_comparison


def evaluate(phase,first,second,output):
    packet=read(phase/'packet/blind_packet.json')
    if first is None or second is None:
        result=dict(status='awaiting_two_human_reviews',metrics=None,independent_accuracy=None,
                    temporal_event_accuracy=None,model_training_steps=0,production_alerts=0)
    else:
        left,right=read(first),read(second)
        reference=agreement(packet,left,right)
        result=dict(reference=reference,comparison=descriptive_comparison(reference,read(phase/'private_predictions/clip_scores.json')),
                    review_sha256={'1':sha(first),'2':sha(second)},independent_accuracy=None,
                    temporal_event_accuracy=None,model_training_steps=0,production_alerts=0)
    output.mkdir(parents=True,exist_ok=True)
    write(output/'evaluation.json',result)
    print(result.get('status',result['reference']['status'] if 'reference' in result else 'pending'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',type=Path,required=True)
    parser.add_argument('--reviewer1',type=Path);parser.add_argument('--reviewer2',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if (args.reviewer1 is None)!=(args.reviewer2 is None):parser.error('Provide both reviews or neither')
    evaluate(args.phase,args.reviewer1,args.reviewer2,args.output)
