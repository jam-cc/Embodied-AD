# Embodied-AD

**Industrial Anomaly Detection through Robotic View Acquisition**

Xi Jiang · Zesheng Yang · Bingzhang Hu · Feng Zheng

[RoboIAD-40 benchmark](https://huggingface.co/datasets/jiang-cc/RoboIAD-40) · [Checkpoints](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) · [Reproduce](docs/REPRODUCE.md) · [Usage guide](GUIDE.md)

**How should a robot look for a defect it has never seen?** A shallow scratch or dent may be visible from only a few reachable camera poses. Embodied industrial anomaly detection couples inspection with viewpoint acquisition. The robot gathers evidence from its wrist camera, chooses its next view using the evidence so far, and decides whether the object is anomalous.

![Fixed-camera inspection, 3D scanning, and embodied inspection with a wrist-mounted camera](docs/figures/embodied-inspection.png)

## Research contributions

- **Task.** Study anomaly detection and robotic view acquisition together. Train with normal products, score each test object across the views actually acquired, and report inspection accuracy alongside the cost of acquiring those views.
- **Benchmark.** RoboIAD-40 provides 40 object categories, 1,352 instances, and 64,896 recorded wrist images. A shared SAPIEN inspection cell supports both prerecorded multi-view evaluation and online camera queries.
- **Method.** Embodied-AD renders a pose-matched normal reference from visual-hull-initialized 3D Gaussian templates and conditions a feature-reconstruction detector on that reference. The active policy adds reachable-view coverage, pose-specific score calibration, and targeted follow-up views.

## Start here

| Goal | Entry point | What you need |
| --- | --- | --- |
| Evaluate on recorded images | [Offline data and protocol](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/offline) | One category shard; foreground masks are packaged separately for training |
| Run a closed-loop inspection | [Online episode](docs/REPRODUCE.md#run-an-online-episode) · [Simulation assets](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/online) | SAPIEN, a Vulkan ray-tracing GPU, and matching category assets |
| Run inference on a fixture | [Quick start](#quick-start) · [Model guide](GUIDE.md) | Checkpoints and the bundled examples; cached references support CPU inference |
| Build references and train | [Training recipe](docs/REPRODUCE.md#train-from-normal-data) · [Calibration and capture format](GUIDE.md#calibrate-camera-poses-and-inspect-physical-captures) | Normal RGB views, foreground silhouettes, and calibrated camera poses |

### Quick start

Use Python 3.10 on Linux. Download `roboiad-hull-v1.tar` and `roboiad-hull-v1.tar.sha256` from [Releases](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) into the checkout root.

```bash
sha256sum -c roboiad-hull-v1.tar.sha256
tar -xf roboiad-hull-v1.tar
python -m pip install -r requirements.txt
python scripts/smoke_test.py --device cpu --cached-references --case examples/bag0/normal/case.json
```

For live reference rendering, CUDA setup, and the full check suite, see the [reproduction instructions](docs/REPRODUCE.md#run-the-examples).

## Release coverage

The **benchmark** covers all 40 categories in both modes. The **hull-v1 checkpoint release** includes `bag0`, `bottle3`, and `bowl5`, with four Gaussian reference templates per category and a shared DINOv2 backbone. The repository includes six scored fixtures. See [model coverage and limitations](MODELS.md).

## Repository map

| Path | Purpose |
| --- | --- |
| [`roboiad/`](roboiad/) | Detection, geometric calibration, and reference rendering |
| [`free_explore.py`](free_explore.py) | Closed-loop inspection policy for SAPIEN |
| [`scripts/`](scripts/) | Inference, verification, reference building, and detector training |
| [`examples/`](examples/) · [`tests/`](tests/) | Calibrated inputs, reference outputs, and regression checks |
| [`GUIDE.md`](GUIDE.md) · [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | Setup, data contracts, and reproducible commands |

## Citation and attribution

> Xi Jiang, Zesheng Yang, Bingzhang Hu, and Feng Zheng. *Embodied-AD: Industrial Anomaly Detection through Robotic View Acquisition.*

See [third-party notices](THIRD_PARTY_NOTICES.md) for source and asset provenance. Project redistribution terms are pending.
