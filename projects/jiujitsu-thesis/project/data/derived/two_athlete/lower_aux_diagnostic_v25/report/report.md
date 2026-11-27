# V25: Human-annotation auxiliary diagnostic

This is COCO development data, NOT an independent BJJ evaluation. No optimizer steps were run.
GT torso anchors align per-image slots only. Left/right side and temporal ID continuity are not scored.
10px is fixed on full-image 640x360 letterbox. Missing automatic pairs count as zero, not dropped.

| Method | Pair / images | Visible location @10px | Visible owner+location @10px | Other-joint proxy alarms |
|---|---:|---:|---:|---:|
| RTMO | 5/6 | 38/45 | 38/45 | 0/16 |
| RTMW | 5/6 | 39/45 | 39/45 | 0/16 |

No change to the current BJJ model or reviewer answers. All validation samples remain optimizer-blocked.
Negatives are conservative GT-derived elbow/wrist proxies, not manually labeled nonjoint truth or exhaustive false-positive rate.
BBox overlap is a selection stratum, not a validated contact/occlusion label.
Images use recorded Flickr CC BY / CC BY-SA 2.0 license signals. Photographer rights/attribution must be checked before public redistribution.

[COCO formats](https://cocodataset.org/#format-data) | [Terms](https://cocodataset.org/#termsofuse)
[RTMO](https://arxiv.org/abs/2312.07526) | [RTMW](https://arxiv.org/abs/2407.08634)
