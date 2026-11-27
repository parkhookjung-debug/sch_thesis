"""Separated weak lower-joint ranking, not verified negative ownership labels."""
import torch


def ownership_loss(output, targets, weights, margin=.2, min_distance=8.):
    if output.shape != targets.shape or output.ndim != 4 or output.shape[:2] != (2,23) or weights.shape != (2,23):
        raise ValueError('Expected paired body23 maps and weak weights')
    h,w=targets.shape[-2:]
    indices=targets[:,:17].flatten(2).argmax(-1)
    x,y=indices%w,indices//w
    separated=((x[0]-x[1]).float().square()+(y[0]-y[1]).float().square()).sqrt() >= min_distance
    valid=(weights[0,:17]>0)&(weights[1,:17]>0)&separated
    valid[:11]=False
    channels=torch.where(valid)[0]
    if len(channels)==0:
        return output.sum()*0.,0
    values=[]
    for row in range(2):
        own=output[row,channels,y[row,channels],x[row,channels]]
        rival=output[row,channels,y[1-row,channels],x[1-row,channels]]
        values.append(torch.relu(margin+rival-own))
    return torch.cat(values).mean(),2*len(channels)
