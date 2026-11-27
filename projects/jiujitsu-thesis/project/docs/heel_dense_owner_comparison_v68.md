# DINO dense appearance paths and past-upper ownership v68

Same 12 development frames / 26 visible lower points / four torso-eligible frames with 10 owner-reference points. Not independent accuracy.

| Method | Position 10px /26 | Owner+position 10px /10 | Owner+position 20px /10 | Reassigned | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| input_slot | 19 | 3 | 4 | 0 | 0 |
| prototype_current | 19 | 3 | 4 | 8 | 0 |
| geometry_current | 19 | 3 | 4 | 6 | 0 |
| graph_current | 19 | 3 | 4 | 4 | 0 |
| prototype_history | 19 | 3 | 4 | 8 | 0 |
| graph_history | 19 | 3 | 4 | 4 | 0 |
| graph_history_selective | 19 | 0 | 0 | 6 | 56 |

## Interpretation

Frozen DINOv2 base at 896px gives contextual 36x64 scene patch descriptors, nominally 10 native pixels per patch. Upscaling does not create new native detail.
Automatic torso-interior seeds are hypotheses. They can include the other athlete, skin, mat or incorrect body parts. Appearance similarity is not identity.
Past prototypes are from <=1s and up to three earlier same-case observed pairs; one-to-one cosine matching abstains on ambiguity. This is not validated persistent athlete tracking.
Dijkstra path costs include local cosine discontinuity and an upper-prototype term. Rival seed barriers and detector-box union constrain paths, not true foreground.
Pure geometric step cost uses identical nodes and seeds as a spatial control. Whole-body visibility and anatomical/left-right correctness are unvalidated.
Coordinates, joint types and current candidate order are fixed. Only owner-slot proposals change. Unsupported proposals retain input slots, except the separately scored selective arm.
Human lower points and torso anchors are used ONLY for scoring after prediction receipt sealing. The existing evaluation slot-to-human mapping and denominators are unchanged.
Unknown reference points are not negative labels. There is no whole-output precision or real-world false-positive estimate, injury probability, joint angle/torque or safety claim.
[DINOv2](https://arxiv.org/abs/2304.07193), [dense correspondence](https://arxiv.org/abs/2305.15347), [geodesic segmentation reference](https://ora.ox.ac.uk/objects/uuid%3Af2502eef-812d-42e5-be27-21c8e05bc8d7).
No Stable Diffusion model, star-convex graph cut, or official benchmark reproduction is performed. SciPy Dijkstra is used for an explicit exploratory appearance-path probe.
