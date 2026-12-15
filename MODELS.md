# RoboIAD hull checkpoints

The release archive contains a shared DINOv2 ViT-B/14 register backbone, a conditioned detector for each of bag0, bottle3 and bowl5, and four Gaussian reference models per category. Training used synthetic normal captures. Each reference has its own initialization metadata. See `models/availability.json` for coverage.

Use RGB, an object silhouette, intrinsics and a calibrated OpenCV world-to-camera transform. The detector compares the query with four rendered normal references in a shared crop. The output is a continuous anomaly score and a spatial map. Use separate validation data for thresholds. Background removal, pose errors, material differences and changes in lighting can affect the scores.

The fixture tests establish numerical consistency on six examples. A short online run checks the policy interface. Neither test establishes generalization to new categories or physical hardware. The package contains no production control system. See THIRD_PARTY_NOTICES.md for the origin of the backbone and source components.

This release supports known-pose inference. The paper’s passive pose-registration module is outside this release. Supply calibrated poses from the benchmark or your own capture system.
