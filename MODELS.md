# RoboIAD-40 demo checkpoints

The **demo checkpoints (3 of 40 categories)** in `hull-v1` include four visual-hull-initialized Gaussian references and one conditioned detector per category. They share a DINOv2 ViT-B/14 register backbone. The full RoboIAD-40 data and simulator cover all 40 categories.

| Category | 3DGS templates | SH degree | Detector bytes | Detector SHA-256 prefix | Obj. AUROC | Img. AUROC | Pix. AP |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| bag0 | 4 | 1 | 471,697,362 | `db52376b95e7` | 0.7917 | 0.6566 | 0.7204 |
| bottle3 | 4 | 3 | 471,697,908 | `05a3e28b0c3b` | 0.9563 | 0.7810 | 0.6693 |
| bowl5 | 4 | 3 | 471,697,544 | `ae770d0e6dd7` | 0.9211 | 0.8150 | 0.1965 |

Results are the single-seed hull rows from the supplementary initialization comparison. Each template has its own initialization metadata. The known-pose evaluation script gives a separate check with supplied simulator calibration. The paper’s passive pose-registration module is outside this release.

Inference uses RGB, a product silhouette, camera intrinsics and a calibrated OpenCV world-to-camera transform. It compares the query with four pose-matched normal references in a shared crop, and returns a continuous anomaly score and map. Calibrate application thresholds on independent normal data. The provided fixtures check numerical consistency and cover simulated examples. The release has no physical-robot evaluation. See [third-party notices](THIRD_PARTY_NOTICES.md) for asset and component terms.
