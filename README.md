# Embodied-AD

Industrial Anomaly Detection through Robotic View Acquisition

This repository contains a known-pose anomaly detector, visual-hull reconstruction, Gaussian reference rendering, detector training and a continuous-view inspection policy for RoboIAD-40. See the [Chinese usage guide](GUIDE.zh.md) for calibration, inference and adaptation.

## Release contents

| Component | Location | Coverage |
| --- | --- | --- |
| RGB, poses, anomalies and training foreground masks | [RoboIAD-40 offline](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/offline) | 40 categories |
| Online SAPIEN renderer and scene assets | [RoboIAD-40 online](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/tree/main/online) | 40 categories |
| Source, tests and small fixtures | This repository | 6 scored examples |
| Detector, four 3DGS templates per category and DINOv2 backbone | GitHub Release asset `roboiad-hull-v1.tar` | bag0, bottle3, bowl5 |

The included checkpoints use visual-hull initialization. Historical 40-category results used a different initialization. This release has no full 40-category hull result or real-robot performance claim.

## Run the examples

Use Python 3.10 on Linux. Download the model archive and its checksum from Releases into the repository root. The CUDA path needs a matching PyTorch build, CUDA toolkit, C++ compiler and Ninja for gsplat. Cached example references also support CPU inference.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c roboiad-hull-v1.tar.sha256
tar -xf roboiad-hull-v1.tar
python scripts/verify_bundle.py
python -m unittest discover -s tests -v
python scripts/smoke_test.py --device cpu --cached-references --case examples/bag0/normal/case.json
# Render all references on the GPU
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_test.py
```

Each case supplies an RGB image, product foreground, camera matrix and OpenCV reference-to-camera transform. Raw anomaly scores require separate calibration. The example masks named `ground_truth_mask.png` are for evaluation only.

## Run an online episode

Follow the simulator README to install SAPIEN and supply the Panda URDF. Extract `online/geometry/bag0.tar.gz` into the simulator's `online/objects/` directory. Extract `offline/shards/bag0.tar` into the GitHub checkout's `data/` directory. The runner reads camera geometry and the instance list from this shard. It acquires new RGB observations through SAPIEN. The simulator provides product silhouettes.

```bash
python -m pip install -r requirements-online.txt
export PYTHONPATH=/path/to/RoboIAD-40/online
export ROBOIAD_DATA="$PWD/data"
CUDA_VISIBLE_DEVICES=0 RENDER_GPU=0 python free_explore.py --cls bag0 --spp 4 --limit 1
```

Use the default 48 samples per pixel and omit `--limit` for all test instances in a category. Single-instance runs cannot estimate AUROC. Results and class-specific calibration caches go to `outputs/eval`. Clear those caches when changing checkpoints or scene assets. The policy uses simulator IK and models motion time. It does not command hardware.

## Train from normal data

Extract `offline/foreground/bag0.tar` into the same `data/` directory. Use a separate model directory to preserve the downloaded checkpoints. The example uses SH degree 1 for bag0. See `hull_sh_degrees.json` for other categories.

```bash
python scripts/prepare_category.py data/bag0
for t in template0 template1 template2 template3
do
  python scripts/build_reference.py --dataset data/bag0/captures.json --template "$t" --models outputs/models --sh-degree 1
done
python scripts/train_detector.py --dataset data/bag0/captures.json --models outputs/models
```

For a CPU geometry check, add `--hull-only` to the reference command. Training requires CUDA and the shared backbone. The packaged recipe supports adaptation and has not been verified to reproduce every original training metric.

## Attribution

See [third-party notices](THIRD_PARTY_NOTICES.md). Project licensing and redistribution approval are pending. The supplied third-party notices apply to their respective components.
