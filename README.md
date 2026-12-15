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
  <a href="docs/REPRODUCE.md"><strong>Reproduce</strong></a>
  &nbsp;·&nbsp;
  <a href="GUIDE.md"><strong>Usage Guide</strong></a>
</p>

![The RoboIAD-40 SAPIEN cell and two views of the same vase, with its defect occluded in view 00 and visible in view 32](docs/figures/embodied-ad-teaser.png)

## Abstract

A robot inspecting a product must decide where to look before it knows whether the product is defective. Small defects may only be visible from a few reachable viewpoints. We formulate **embodied industrial anomaly detection** as a closed-loop inspection task in which the robot selects new views from evidence seen so far and makes a decision for the object. We introduce **RoboIAD-40**, a benchmark with prerecorded views and an interactive inspection cell, and **Embodied-AD**, a method that compares each camera observation with a pose-matched normal reference and uses calibrated anomaly evidence to guide follow-up views.

## RoboIAD-40 | One benchmark, two protocols

**40 categories &nbsp;·&nbsp; 1,352 object instances &nbsp;·&nbsp; 64,896 wrist-camera images**

| Protocol | What the benchmark provides | Where to start |
| --- | --- | --- |
| **Offline** | 48 calibrated views per object, train/test manifests and pixel-level defect masks | [Download a category](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/offline) |
| **Online** | An interactive SAPIEN cell, a wrist-mounted camera and matching category assets | [Set up the simulator](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/online) · [Run an episode](docs/REPRODUCE.md#run-an-online-episode) |

The robot or detector learns from normal products. Online, the policy can acquire new camera views and uses only its observation history to decide where to look. Compare approaches on object-level detection and the cost of acquiring views. The [dataset card](https://huggingface.co/datasets/jiang-cc/RoboIAD-40) explains the split and annotation conventions.

## Method

**Pose-matched comparison.** Visual-hull-initialized 3D Gaussian models of normal products render a reference at the observed camera pose. A conditioned feature-reconstruction detector scores deviations from these references.

**Evidence-guided acquisition.** The active policy covers reachable views, calibrates evidence by camera pose, and acquires additional views near suspicious observations. [See the task comparison figure.](docs/figures/embodied-inspection.png)

## Run Embodied-AD

| Goal | Instructions |
| --- | --- |
| Check the installation with a released fixture | [Quick start](docs/REPRODUCE.md#run-the-examples) |
| Reproduce an online inspection episode | [Online reproduction](docs/REPRODUCE.md#run-an-online-episode) |
| Calibrate a camera or adapt to a new object | [Model usage guide](GUIDE.md) |
| Build new Gaussian references and train | [Training on normal data](docs/REPRODUCE.md#train-from-normal-data) |

The **hull-v1** checkpoint release covers `bag0`, `bottle3`, and `bowl5`, with four Gaussian references per category. The benchmark itself covers all 40 categories. See the [model card](MODELS.md) for expected inputs, verification, and limitations.

## Citation and attribution

> Xi Jiang, Zesheng Yang, Bingzhang Hu, and Feng Zheng. *Embodied-AD: Industrial Anomaly Detection through Robotic View Acquisition.*

See [third-party notices](THIRD_PARTY_NOTICES.md) for provenance. Project redistribution terms are pending.
