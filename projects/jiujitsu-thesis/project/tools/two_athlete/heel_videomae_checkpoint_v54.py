"""Value-preserving mapping of the pinned HF checkpoint's legacy q/v bias names."""
import re


def bias_names(state,layers=12,hidden=768):
    expected={f'videomae.encoder.layer.{i}.attention.attention.{name}' for i in range(layers) for name in ('q_bias','v_bias')}
    seen={k for k in state if re.fullmatch(r'videomae\.encoder\.layer\.\d+\.attention\.attention\.[qv]_bias',k)}
    if seen!=expected:raise ValueError('Exact legacy bias set required, no guessed initialization')
    result=dict(state);mapping={}
    for old in sorted(expected):
        new=old.rsplit('.',1)[0]+('.query.bias' if old.endswith('.q_bias') else '.value.bias')
        if new in state or tuple(state[old].shape)!=(hidden,):raise ValueError('Bias collision/shape differs')
        result[new]=result.pop(old);mapping[old]=new
    if len(result)!=len(state):raise ValueError('State tensor count changed')
    return result,mapping
