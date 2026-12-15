<h1 align="center">Embodied-AD</h1>

<p align="center"><strong>Industrial Anomaly Detection through Robotic View Acquisition</strong></p>

<p align="center">
  Xi Jiang &nbsp;·&nbsp; Zesheng Yang &nbsp;·&nbsp; Bingzhang Hu &nbsp;·&nbsp; Feng Zheng
</p>

<p align="center">
  <sub>Southern University of Science and Technology &nbsp;·&nbsp; Spatialtemporal AI &nbsp;·&nbsp; Anhui Institute of Optics and Fine Mechanics, Chinese Academy of Sciences</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/jiang-cc/RoboIAD-40"><strong>Benchmark &amp; Simulator</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1"><strong>Model Weights</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/site/"><strong>Project Page</strong></a>
  &nbsp;·&nbsp;
  <a href="GUIDE.md"><strong>Usage Guide</strong></a>
</p>

![The RoboIAD-40 SAPIEN cell and two views of the same vase, with its defect occluded in view 00 and visible in view 32](docs/figures/embodied-ad-teaser.png)

## Where should the robot look next?

A robot may only see a subtle defect from a few reachable poses. Embodied-AD studies detection and camera acquisition in a closed loop, using only evidence acquired so far.

**Explore the visual examples.** The [project-page source](docs/site/) includes an interactive recorded-view browser, a 3D defect explorer with 48 recorded camera directions, and a replay of an actual SAPIEN smoke test. Open `docs/site/index.html` in a browser.

## RoboIAD-40

**40 categories · 1,352 objects · 64,896 wrist-camera images**

| Offline | Online |
| --- | --- |
| Score 48 calibrated views per test object. [Data and annotations](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/offline) | Acquire new views in SAPIEN. [Simulator](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/online) · [Run an episode](docs/REPRODUCE.md#run-an-online-episode) |

The benchmark spans 40 categories. [hull-v1](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) includes checkpoints for `bag0`, `bottle3`, and `bowl5`. The release supports known-pose inference. The passive pose-registration module used in the paper is outside this release.

## Documentation
Project code and project-trained weights use the [MIT License](LICENSE). See [third-party terms](THIRD_PARTY_NOTICES.md) for other components.

[Reproduce a result](docs/REPRODUCE.md) · [Inference and calibration](GUIDE.md) · [Model scope](MODELS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

> Xi Jiang, Zesheng Yang, Bingzhang Hu, and Feng Zheng. *Embodied-AD: Industrial Anomaly Detection through Robotic View Acquisition.*
