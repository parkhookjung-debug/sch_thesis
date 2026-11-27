# First VideoMAE load attempt preserved

The first strict load stopped before feature inference. The legacy checkpoint used
q_bias/v_bias while Transformers 5.18 used query.bias/value.bias. The 24 missing
and 24 unexpected bias keys were not ignored and no random missing tensors were
accepted. Encoder examples: 0. Optimizer updates: 0.

The original method_plan.json, model files and first_prepare_v54.py /
first_infer_v54.py are retained here. A new output namespace is used for the
value-preserving compatibility mapping. The mapping is limited to the exact 24
known bias names and is followed by strict loading of the complete state.

Legacy official implementation:
https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/videomae/modeling_videomae.py

The old implementation explicitly passed q_bias/v_bias to F.linear. The new
implementation uses the same values as nn.Linear bias. This does not by itself
assert identical full-model outputs across all library versions or benchmarks.
