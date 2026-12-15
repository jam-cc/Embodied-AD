# Licensing and provenance

The project's own code and project-trained `hull-v1` detector and Gaussian-reference weights are available under the [MIT License](LICENSE). Third-party components and dataset assets retain their respective terms.

| Component | Terms and provenance |
| --- | --- |
| DINOv2 source and ViT-B/14 register backbone | Apache-2.0. The vendored source retains the Meta notices. The release includes the [upstream backbone file](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth). See [DINOv2](https://github.com/facebookresearch/dinov2). |
| Decoder source derived from Dinomaly2 | Apache-2.0 as stated in the [Dinomaly2 README](https://github.com/guojiajeremy/Dinomaly2). The vendored decoder retains applicable Meta and DINO/timm attributions. See [the bundled Apache-2.0 text](licenses/Apache-2.0.txt). |
| Dataset and visual fixtures | The RoboIAD-40 fixtures and website previews illustrate synthetic benchmark captures or derived geometry. See the [dataset card](https://huggingface.co/datasets/jiang-cc/RoboIAD-40) for asset provenance. The project's MIT grant does not change upstream dataset or asset terms. |
| Installed dependencies | PyTorch, torchvision, gsplat, NumPy, SciPy, OpenCV, Pillow, matplotlib, plyfile and SAPIEN retain the terms of their respective distributions. |

The project does not bundle SAM3 model weights. The three project-trained detectors and twelve Gaussian references use synthetic normal images. Initialization metadata is included with their model files.
