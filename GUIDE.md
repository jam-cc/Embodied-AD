# RoboIAD model usage guide

The `hull-v1` release provides visual-hull 3D Gaussian Splatting (3DGS) references and known-pose anomaly detection. It includes models for three RoboIAD-40 categories trained on synthetic data. For a physical inspection setup, build references from normal captures of the target object, adapt the detector, and calibrate thresholds on held-out normal data.

## Package contents

| Path | Contents |
| --- | --- |
| `roboiad/` | Inference API, calibration checks, shared cropping, four-reference fusion, visual-hull reconstruction and detector |
| `models/{bag0,bottle3,bowl5}/` | One detector and four hull-initialized 3DGS references per category, with full-precision weights and provenance |
| `weights/` | Shared DINOv2 ViT-B/14 backbone with register tokens |
| `examples/` | Six scored fixtures and twelve example normal captures |
| `scripts/` and `tests/` | Bundle verification, inference, reference building, detector training, threshold calibration and regression checks |

## Install and run inference

The tested environment was Linux x86-64, Python 3.10, PyTorch 2.6.0, torchvision 0.21.0 and gsplat 1.5.3 on an RTX A6000. The first gsplat run may compile extensions. Install a matching CUDA toolkit, a C++ compiler and Ninja for live rendering.

Download `roboiad-hull-v1.tar` and its checksum from the [GitHub Release](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1) into your Git checkout. Run the commands below from the checkout root. The archive includes the backbone for local inference. Dependency installation requires network access or predownloaded wheels.

```bash
sha256sum -c roboiad-hull-v1.tar.sha256
tar -xf roboiad-hull-v1.tar

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python scripts/verify_bundle.py
python -m unittest discover -s tests -v

# Run all six fixtures with live 3DGS references.
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_test.py --device cuda:0

# Run one fixture with cached references on CPU.
python scripts/smoke_test.py --device cpu --cached-references --case examples/bag0/normal/case.json
```

Run inference on a single anomalous example.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer.py \
  --case examples/bag0/anomaly/case.json --out outputs/bag0_anomaly
```

The output includes a continuous `image_score`, a raw `.npy` anomaly map and a preview image. Each preview uses its own maximum for normalization. Use the raw maps or scores when comparing images quantitatively.

## Calibrate camera poses and inspect physical captures

Supply the following for each frame.

| Input | Convention |
| --- | --- |
| RGB image | `uint8`, shape `H × W × 3`, RGB channel order |
| Foreground mask | Shape `H × W`, with nonzero values on the object. Supply masks from your own segmentation pipeline. |
| `K` | 3 × 3 camera intrinsics for the undistorted image. Update the intrinsics whenever you crop or resize the image. |
| `T_camera_reference` | 4 × 4 rigid transform from the reference model frame to the OpenCV optical frame. The camera axes point right, down and forward. |

The notation `T_A_B` maps column vectors from frame B to frame A. Combine robot forward kinematics with the hand–eye transform and the reference pose in the robot base frame.

```text
T_base_camera      = T_base_tool @ T_tool_camera
T_camera_reference = inverse(T_base_camera) @ T_base_reference
```

Update `T_base_reference` after moving the object. Use translation units consistent with the 3DGS reference. Metres are recommended when building your own models. The shipped references use their simulation training scene as the reference frame.

```python
from roboiad.geometry import camera_from_reference
from roboiad.runtime import Inspector, object_score

inspector = Inspector("bag0", device="cuda:0")
T_camera_reference = camera_from_reference(T_base_camera, T_base_reference)
result = inspector.inspect(rgb_uint8, foreground_mask, K, T_camera_reference)
score = result["image_score"]

# Aggregate scores from views already acquired for the same object.
object_level_score = object_score(acquired_view_scores)
```

Start Python from the checkout root or install the package with `python -m pip install -e .`. See [the robot adapter example](examples/robot_adapter.py) for composing the transforms. If the object pose is unknown, estimate the reference pose upstream and validate the registration error. This inference path uses supplied poses and issues no robot commands.

## Build references from normal captures

Use [the example capture manifest](examples/normal_captures/dataset.json) as a template. Collect four distinct normal instances named `template0` through `template3`, and align their reference frames. Each frame needs an RGB image, foreground mask, intrinsics and reference-to-camera transform. Specify image and mask paths relative to the manifest.

The example manifest has three views per instance for checking the format. Capture enough views to cover the object's surfaces. RoboIAD-40 uses 48 views per instance. Include only normal objects in the reconstruction and training sets.

```bash
for template in template0 template1 template2 template3
do
  CUDA_VISIBLE_DEVICES=0 python scripts/build_reference.py \
    --dataset my_capture/dataset.json --template "$template" --models my_models
done
```

The builder uses calibrated cameras, foreground masks and RGB. Default settings include 64³ and 128³ hull grids, a 0.92 mask agreement threshold, visibility in at least 80% of views, up to 30,000 initial points, 30,000 3DGS iterations, an MCMC cap of 35,000 Gaussians and an SH regularization weight of 0.03. The default spherical harmonic degree is 3. Validate a lower degree for your material if needed.

Use `--hull-only` for a CPU geometry check. Use `--iters 1` to test the optimizer setup. The builder refuses to overwrite an existing `gs.pt`.

## Adapt the detector and calibrate scores

After building all four references, train the detector on normal captures.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_detector.py \
  --dataset my_capture/dataset.json --models my_models --steps 3000
```

The trainer uses known poses, references from other normal instances, feature erase, 20% reference dropout and AdamW. You can initialize the trainable modules with `--initial-checkpoint models/bag0/detector.pt`. Evaluate transfer to your own category or capture setup separately. The training script caches frozen features on the CPU, so memory use grows with the number of frames. A 192-frame run can use several gigabytes.

Put the adapted category directory under `my_deployment/models/` and copy the shared backbone to `my_deployment/weights/`. Pass the deployment root explicitly.

```python
inspector = Inspector("my_part", root="my_deployment", device="cuda:0")
```

Collect raw scores on held-out normal data using the same pipeline as deployment, then estimate an empirical image-level threshold.

```bash
python scripts/calibrate_threshold.py --normal-scores normal_validation_scores.json
```

Calibrate object-level thresholds separately using object-level scores. Keep anomalous test cases out of threshold selection.

## Interpret the examples

- The six fixtures exercise model loading, camera conventions, rendering, cropping and scoring. Use a full benchmark split to estimate AUROC or average precision.
- The anomalous fixture for each category is the first path-sorted view with a visible defect annotation.
- Cached references apply only to the fixture's category, intrinsics, pose and image size. The runtime checks the calibration digest before using them.
- `expected.json` records reference scores from the original implementation. [The numerical parity report](tests/numerical_parity.json) records the corresponding map checks.
- Models and fixtures were prepared in simulation. Establish performance separately on your physical inspection setup.

See [third-party notices](THIRD_PARTY_NOTICES.md) and [bundle checksums](SHA256SUMS) for provenance and integrity checks.
