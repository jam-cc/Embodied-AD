# Source and model provenance

- The conditioned detector and hull/GS integration are extracted/adapted from this research project's implementation. No new general redistribution license is assigned to the project's own code or trained checkpoints by this handoff package.
- `roboiad/vendor/dinov2/` retains the upstream Meta/Facebook copyright and Apache-2.0 source notices. Upstream: https://github.com/facebookresearch/dinov2 . The bundled backbone is `dinov2_vitb14_reg4_pretrain.pth`; original model source URL: https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth . It was copied from the existing local cache, not redownloaded or retrained.
- `roboiad/decoder/vision_transformer.py` retains its Facebook Apache-2.0 header and original DINO/timm attribution. Related decoder helper source comes from the project's local Dinomaly2 checkout: https://github.com/guojiajeremy/Dinomaly2 . The accompanying Apache-2.0 text is retained under `licenses/Apache-2.0.txt`; source-level notices are preserved.
- `gsplat`, PyTorch, torchvision, NumPy, SciPy, OpenCV, Pillow, matplotlib and plyfile are installed dependencies; their packages and licenses are not replaced by this source bundle.
- Three category detectors and twelve GS templates are this project's hull-initialized experiment artifacts, with their initialization metadata retained under `models/`. They were not trained on real robot captures.
- Images and masks are small research-project synthetic fixtures from RoboIAD-40. They are included for development testing; this package is not a complete dataset release.

Consult the preserved source notices and upstream model/dependency terms when redistributing those components. This document records provenance, not a substitute license for upstream assets.
