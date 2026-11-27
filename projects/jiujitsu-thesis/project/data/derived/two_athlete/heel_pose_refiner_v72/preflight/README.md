# v72 acquisition preflight

2026-10-08: initial acquisition was rejected before reading the annotation member.
Official ZIP metadata: person_keypoints_train2017.json has 238884731 uncompressed
bytes and 71011080 compressed bytes; CRC 3612138577.
ZIP ETag: "f4bbac642086de4f52a3fdda2de5fa2c".
The metadata check used 684 range bytes, excluding HTTP HEAD.

Initial compressed-member ceiling was 60 MiB with 64 MiB transfer budget.
After checking metadata, the ceiling was raised to 80 MiB and the budget to 96 MiB.
Uncompressed ceiling stays 300 MiB. Photo limit stays 48 with 32 MiB total photo budget.
Image selection, targets, optimizer settings and metric thresholds were unchanged.
No annotation member, photos, model inference or optimizer updates preceded this fix.
The original data code is retained alongside this note.
