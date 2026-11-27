# Pre-inference protocol snapshot

This folder contains the first prepared v70 plan, before new PMPose, SAM or
MaskPose image inference. No predictions, scoring or training ran under it.

The generic lower-point helper marked all body23 sources as MaskPose. The
PMPose baseline metadata was corrected before inference. Original plan/code
are retained here; the executed protocol is v70-r1 in
`../heel_instance_masks_v70_r1` with its own immutable plan and code hashes.

Model initialization preflight loaded verified SAM weights without supplying
an image. It made no encoder/decoder image examples or weight updates.
