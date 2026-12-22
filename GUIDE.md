# RoboIAD model usage guide

The `hull-v1` release provides visual-hull 3D Gaussian Splatting (3DGS) references and known-pose anomaly detection. It includes demo checkpoints (3 of 40 categories) trained on synthetic data. For a physical inspection setup, build references from normal captures of the target object, adapt the detector, and calibrate thresholds on held-out normal data.

For camera policies, custom detectors, motion limits and paired evaluations, see the [active inspection API](docs/ACTIVE_API.md). Its RGB examples run independently of the trained weights.

## Package contents

| Path | Contents |
| --- | --- |
| `roboiad/` | Inference API, calibration checks, shared cropping, four-reference fusion, visual-hull reconstruction and detector |
| `models/{bag0,bottle3,bowl5}/` | One detector and four hull-initialized 3DGS references per category, with full-precision weights and provenance |
| `weights/` | Shared DINOv2 ViT-B/14 backbone with register tokens |
| `examples/` | Six scored fixtures and twelve example normal captures |
| `scripts/` and `tests/` | Inference, reference building, detector training, threshold calibration and regression checks |

## Setup and inference outputs

See [Reproduce](docs/REPRODUCE.md#run-the-examples) for dependencies, archive setup and runnable examples.

Inference returns a continuous `image_score`, an anomaly map and a preview. Each preview is normalized to its own maximum. Use the raw scores or maps to compare images.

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

## Prepare normal captures

Use the [example capture manifest](examples/normal_captures/dataset.json) to collect four distinct normal instances, `template0` through `template3`, with aligned reference frames. Provide RGB, foreground mask, intrinsics and reference-to-camera transform for each view. Store relative image and mask paths in the manifest. The example's three views per template illustrate the file format. Capture enough views to cover the actual object surfaces.

See the [training procedure](docs/REPRODUCE.md#train-from-normal-data) for reference building and detector adaptation. Once weights are under `my_deployment/models/` and `my_deployment/weights/`, provide the model root explicitly.

```python
inspector = Inspector("my_part", root="my_deployment", device="cuda:0")
```

Calibrate image and object thresholds separately with held-out normal examples scored by the deployed pipeline.

## Interpret the examples

- The six fixtures exercise model loading, camera conventions, rendering, cropping and scoring. Use a full benchmark split to estimate AUROC or average precision.
- The anomalous fixture for each category is the first path-sorted view with a visible defect annotation.
- Cached references apply only to the fixture's category, intrinsics, pose and image size. The runtime checks the calibration digest before using them.
- `expected.json` records reference scores from the original implementation. [The numerical parity report](tests/numerical_parity.json) records the corresponding map checks.
- Models and fixtures were prepared in simulation. Establish performance separately on your physical inspection setup.

See [third-party notices](THIRD_PARTY_NOTICES.md) for provenance.
