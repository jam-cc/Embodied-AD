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

**A robot inspects a product from multiple angles.** Embodied-AD compares each wrist image with normal objects rendered at the same camera pose to locate defects.

[Compare detectors](https://jam-cc.github.io/Embodied-AD/#comparison) · [Run the trained model](docs/REPRODUCE.md#run-the-examples) · [Get RoboIAD-40](#roboiad-40) · [Try your own algorithm](#try-your-own-algorithm)

[![A simulated robot aims its wrist camera at a bag on a conveyor. The corresponding camera image and Embodied-AD heatmap show a bulge along the lower seam.](docs/figures/embodied-ad-teaser.png)](https://jam-cc.github.io/Embodied-AD/#demonstration)

**Pose-matched detection.** The detector achieves the highest mean image AUROC (**0.929**) and pixel AP (**0.478**) among seven methods on [four public benchmarks](#four-public-benchmarks). [Inspect the four reference maps](https://jam-cc.github.io/Embodied-AD/#perception) and see where the detector still makes mistakes.

**RoboIAD-40.** Study the same 1,352 products from 48 recorded viewpoints per object and in a simulated inspection cell. We include a [simple view-selection baseline](#active-view-acquisition-replay) and [interfaces for your own detectors and controllers](docs/ACTIVE_API.md).

## Why the camera pose matters

On offline RoboIAD-40, conditioning on a random viewpoint drops pixel AP below the unconditioned detector. Matching the viewpoint improves it from **0.461 to 0.530**. The examples below show where the response shifts.

![Helmet and turtle localization on identical crops. A pose-matched reference improves offline RoboIAD-40 pixel AP from 0.461 without conditioning to 0.530. A random pose yields 0.348.](docs/figures/pose-alignment.png)

On the **helmet**, SplatPose+ responds along the rim and Dinomaly2 also highlights the left edge. Embodied-AD peaks at the dent. On the **turtle**, its response concentrates on the missing piece. The maps use individual color scales. The table reports the offline RoboIAD-40 ablation across all 40 categories.

## Perception architecture

![Training normal 3D Gaussian templates, estimating the query pose and conditioning DINOv2 feature reconstruction on a pose-aligned render](docs/figures/pose-conditioned-method.png)

We fit a 3D Gaussian model to each normal training object. A decoder uses its rendered image to reconstruct the query’s features. On RoboIAD-40, we take the minimum reconstruction error at each pixel across four references. A region that looks unusual against all four stays bright. [Inspect each reference and the fused map](https://jam-cc.github.io/Embodied-AD/#perception).

![One normal reference also flags the background beside the bag. Combining all four maps suppresses that response and keeps the bulge bright.](docs/figures/reference-fusion.png)

### Reproduce the bag example

Use the [model setup](docs/REPRODUCE.md#run-the-examples) to extract the backbone and `bag0` checkpoint. The repository includes the camera pose and four cached renders for this query.

```bash
python scripts/infer.py --device cpu --cached-references \
  --case examples/bag0/anomaly/case.json --out outputs/bag0
```

Expect an image score near **0.4159** in `outputs/bag0/result.json`. Inspect `full_image_map.npy` for pixel scores. This is a numerical check on one image. The paper’s passive evaluation estimates camera poses.

## Results

### Four public benchmarks

Passive Embodied-AD has the highest **mean image AUROC and pixel AP** among the seven methods evaluated in the [paper](https://arxiv.org/pdf/2612.24290). Each cell reports image AUROC / pixel AP. Bold marks the best score for each metric.

| Method | MAD-Sim | MAD-Real | RAD | PIAD-Sim | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| SplatPose | 0.940 / 0.571 | 0.506 / 0.058 | 0.531 / 0.183 | 0.857 / 0.308 | 0.708 / 0.280 |
| SplatPose+ | 0.964 / **0.630** | 0.788 / 0.282 | 0.803 / 0.235 | 0.819 / 0.258 | 0.844 / 0.351 |
| PIAD | **0.972** / 0.507 | 0.643 / 0.099 | 0.637 / 0.292 | 0.936 / **0.369** | 0.797 / 0.317 |
| PatchCore | 0.772 / 0.172 | 0.622 / 0.189 | 0.770 / 0.315 | 0.941 / 0.265 | 0.776 / 0.235 |
| UniNet | 0.685 / 0.088 | 0.596 / 0.225 | 0.759 / 0.373 | 0.905 / 0.359 | 0.736 / 0.261 |
| Dinomaly2 | 0.652 / 0.098 | 0.713 / 0.259 | 0.924 / 0.560 | 0.853 / 0.323 | 0.786 / 0.310 |
| **Embodied-AD** | 0.969 / 0.613 | **0.838 / 0.384** | **0.954 / 0.563** | **0.956** / 0.352 | **0.929 / 0.478** |

[Compare localization maps](https://jam-cc.github.io/Embodied-AD/#comparison) on MAD-Real, MAD-Sim and RoboIAD-40.

### Offline RoboIAD-40

| Method | Obj. AUROC | Img. AUROC | Pix. AP |
| --- | ---: | ---: | ---: |
| Dinomaly2 | 0.850 | 0.794 | 0.461 |
| PatchCore | 0.754 | 0.700 | 0.180 |
| Embodied-AD (passive) | **0.899** | **0.837** | **0.530** |

### Online RoboIAD-40

| Strategy | Obj. AUROC | Top-view Pix. AP | Views | Modeled time |
| --- | ---: | ---: | ---: | ---: |
| Passive, full acquisition | 0.892 | 0.592 | 48.0 | 26.6 s |
| Passive, sparse acquisition | 0.884 | — | 15.6 | — |
| Embodied-AD (active baseline) | **0.919** | **0.600** | **15.1** | **10.9 s** |

The online comparison uses executed poses and reports pixel AP on each defective object’s highest-scoring calibrated view. Across all acquired views, pooled pixel AP is 0.439 for active and 0.496 for passive inspection. The 2.44× modeled speedup excludes one-time per-category calibration.

The RoboIAD-40 tables report the paper’s 40-category experiments. The three demo checkpoints cannot reproduce the full aggregate.

## RoboIAD-40

[![RoboIAD-40 dataset construction, offline views, online robot control, defect examples and statistics](docs/site/assets/roboiad40-dataset.png)](https://huggingface.co/datasets/jiang-cc/RoboIAD-40)

**40 categories · 1,352 objects · 64,896 wrist-camera images**

| Offline | Online |
| --- | --- |
| Score all 48 views or request a subset. [Data and annotations](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/offline) | Acquire new views in SAPIEN. [Simulator](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/online) · [Run an episode](docs/REPRODUCE.md#run-an-online-episode) |

The benchmark spans 40 categories. [hull-v1](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) contains demo checkpoints (3 of 40 categories) for `bag0`, `bottle3`, and `bowl5`. The release supports known-pose inference. The passive pose-registration module used in the paper is outside this release.

[Explore the defect in 3D](https://jam-cc.github.io/Embodied-AD/#geometry) · [Load one category](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/blob/main/offline/README.md)

## Active view acquisition replay

This baseline plans a coverage tour and checks the highest pose-calibrated score from two nearby angles. [Follow the robot and wrist cameras through all 15 steps](https://jam-cc.github.io/Embodied-AD/#replay). For `bag0/bulge0`, the strongest response during the 13-view coverage pass is at step 12. The robot then changes the angle by +8° and −12° to see whether that response persists.

| 12 · Peak | 13 · End of coverage | 14 · First check | 15 · Second check |
| --- | --- | --- | --- |
| ![Peak view](docs/site/assets/bag0-acquired-12.webp) | ![Last coverage view](docs/site/assets/bag0-acquired-13.webp) | ![First refinement](docs/site/assets/bag0-acquired-14.webp) | ![Second refinement](docs/site/assets/bag0-acquired-15.webp) |
| z = 23.06 | z = 20.88 | z = 8.83 | z = 10.66 |

The median of steps 12, 14 and 15 lowers the peak to **10.66**. Step 13 now determines the object score. Across defective objects in the paper, the defect is visible in 91.3% of follow-up views and 68.5% of coverage views. The replay follows the historical IK-only trajectory. Today’s default simulator also checks sampled paths and joint limits, which can change the accepted views.

## Try your own algorithm

From the checkout root on Linux with Python 3.10, start with one category (about 348 MB). This example runs on CPU without checkpoints or a simulator.

```bash
python -m pip install -r requirements-active.txt huggingface_hub
python scripts/prepare_active.py --snapshot snapshot --data data \
  --category bag0 --download --recorded-only
export PYTHONPATH="$PWD/examples"
python scripts/evaluate_active.py --category bag0 --mode recorded \
  --policy active_plugins:TwoLook --detector active_plugins:Edges \
  --limit 2 --max-views 4 --max-attempts 8 \
  --out outputs/recorded-TwoLook-Edges
```

Expect two episodes in `outputs/recorded-TwoLook-Edges/bag0.json`. Each requests views 00 and 01 and ends with `policy_stop`. The paired NPZ contains evaluation maps and masks. The gradient detector tests the interface. Use the [trained model guide](docs/REPRODUCE.md) for Embodied-AD inference.

**Change one component at a time.** Copy [examples/active_plugins.py](examples/active_plugins.py) to `examples/mine.py`. Both plugins receive `reset(context)` at the start of each object.

| Research question | Change | Keep fixed |
| --- | --- | --- |
| Does a new view policy help? | Edit `TwoLook.act(history, remaining)` and pass `--policy mine:TwoLook`. Return a camera index inside `Action` or `None` to stop. | Detector, seed, backend and budgets |
| Does a better detector help? | Edit `Edges.predict(observation)` and pass `--detector mine:Edges`. Return a score and optional heatmap in `Prediction`. | Use `--policy fixed` for matched inputs in recorded mode. |

Use a new `--out` directory for each run. The evaluator withholds labels and future images from both callbacks. For continuous control, switch to [online mode](docs/ACTIVE_API.md#online-control) and return a camera pose or seven joint positions. Compare accepted views, rejected attempts, travel and modeled time alongside accuracy.

[Generate a command](https://jam-cc.github.io/Embodied-AD/#start) · [Typed interfaces](roboiad/active/api.py) · [Motion budgets and checks](docs/ACTIVE_API.md#budgets-and-motion) · [Reuse the paper’s coverage plan](docs/ACTIVE_API.md#metrics-and-reproducibility)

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
