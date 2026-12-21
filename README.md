<h1 align="center">Embodied-AD</h1>

<p align="center"><strong>Industrial Anomaly Detection through Robotic View Acquisition</strong></p>

<p align="center">
  Xi Jiang &nbsp;·&nbsp; Zesheng Yang &nbsp;·&nbsp; Bingzhang Hu &nbsp;·&nbsp; Feng Zheng
</p>

<p align="center">
  <sub>Southern University of Science and Technology &nbsp;·&nbsp; Spatialtemporal AI &nbsp;·&nbsp; Anhui Institute of Optics and Fine Mechanics, Chinese Academy of Sciences</sub>
</p>

<p align="center">
  <img alt="Accepted to AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-303E51">
  <a href="https://arxiv.org/abs/2612.24290"><img alt="arXiv 2612.24290" src="https://img.shields.io/badge/arXiv-2612.24290-B31B1B"></a>
  <a href="https://huggingface.co/datasets/jiang-cc/RoboIAD-40"><img alt="RoboIAD-40 on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-RoboIAD--40-FFD21E"></a>
  <a href="https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1"><img alt="Demo model release" src="https://img.shields.io/badge/Release-hull--v1-345D82"></a>
  <a href="LICENSE"><img alt="Project code and weights MIT license" src="https://img.shields.io/badge/License-MIT-35765F"></a>
  <a href="https://jam-cc.github.io/Embodied-AD/"><img alt="Interactive project page" src="https://img.shields.io/badge/Project-Page-345D82"></a>
</p>

**Defect inspection from a robot's point of view.** Embodied-AD detects subtle industrial defects in the views a robot's wrist camera acquires. Its online controller is deliberately simple, leaving learned view acquisition open for future work.

**0.919 object AUROC · 15.1 views · 2.44× modeled speedup**
*Paper results on the 40-category online benchmark. Demo checkpoint coverage is described below.*

## Method

![Normal Gaussian references are reconstructed from calibrated training views and rendered at the query pose; conditioned feature reconstruction highlights defects](docs/figures/pose-conditioned-method.png)

Embodied-AD conditions feature reconstruction on normal Gaussian references rendered at the query pose. In online inspection it covers reachable views, then uses follow-up observations to verify the most suspicious coverage view before scoring the object.

![SAPIEN inspection cell and two views of the same defective vase](docs/figures/embodied-ad-teaser.png)

Explore the live [interactive project page](https://jam-cc.github.io/Embodied-AD/) (source in [`docs/site/`](docs/site/)) for pose-aligned detection heatmaps, recorded view overlays, 3D geometry, and a synchronized 15-view online acquisition replay.

## RoboIAD-40

**40 categories · 1,352 objects · 64,896 wrist-camera images**

| Offline | Online |
| --- | --- |
| Score 48 calibrated views per test object. [Data and annotations](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/offline) | Acquire new views in SAPIEN. [Simulator](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/online) · [Run an episode](docs/REPRODUCE.md#run-an-online-episode) |

The benchmark spans 40 categories. [hull-v1](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) contains demo checkpoints (3 of 40 categories) for `bag0`, `bottle3`, and `bowl5`. The release supports known-pose inference. The passive pose-registration module used in the paper is outside this release.

## Results

### Offline RoboIAD-40

| Method | Obj. AUROC | Img. AUROC | Pix. AP |
| --- | ---: | ---: | ---: |
| Dinomaly2 | 0.850 | 0.794 | 0.461 |
| PatchCore | 0.754 | 0.700 | 0.180 |
| Embodied-AD (passive) | **0.899** | **0.837** | **0.530** |

### Online acquisition

| Strategy | Obj. AUROC | Pix. AP | Views | Modeled time |
| --- | ---: | ---: | ---: | ---: |
| Passive, full acquisition | 0.892 | 0.592 | 48.0 | 26.6 s |
| Embodied-AD (active) | **0.919** | **0.600** | **15.1** | **10.9 s** |

These are the paper's full 40-category experiments. The demo checkpoints (3 of 40 categories) cannot reproduce the full benchmark aggregate.

## Quick start

Download the [backbone and bag0 demo archives](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) for a cached-reference CPU example. Follow the [five-minute setup](docs/REPRODUCE.md#run-the-examples). Other category archives and the original all-in-one archive are available from the same release.

## Documentation
Project code and project-trained weights use the [MIT License](LICENSE). See [third-party terms](THIRD_PARTY_NOTICES.md) for other components.

[Reproduce a result](docs/REPRODUCE.md) · [Inference and calibration](GUIDE.md) · [Model scope](MODELS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

```bibtex
@inproceedings{jiang2027embodiedad,
  title         = {Embodied-AD: Industrial Anomaly Detection through Robotic View Acquisition},
  author        = {Jiang, Xi and Yang, Zesheng and Hu, Bingzhang and Zheng, Feng},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2612.24290},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
