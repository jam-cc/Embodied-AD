# RoboIAD-40 active inspection API

Use this API to compare controllers and detectors on the same held-out instances. The recorded backend needs only CPU dependencies. The online backend uses the local SAPIEN renderer with sampled motion checks. Both support independent Python plugins.

## Run one category

Run from the checkout root on Linux with Python 3.10. Use a fresh environment. This example downloads and verifies just the recorded `bag0` shard.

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

First, the preparation script prints a visibility check for `bag0/bulge0`. View 00 has zero annotated pixels and view 01 has 1,916. Both have object label 1. Evaluation then selects two test objects by seed. Check `episodes` in the JSON for two successful requests and `policy_stop` per object.

## Online control

Use a Vulkan ray-tracing GPU. Install `mani_skill==3.0.1` or set `PANDA_URDF` to the absolute path of `panda_v3.urdf` with its companion meshes. Select the GPU for your machine. The same plugins can now request new poses. In this example the second request moves horizontally toward the response peak by at most 6 mm. The four travel and time caps below apply to each object independently.

```bash
python -m pip install -r requirements-active.txt huggingface_hub
python scripts/prepare_active.py --snapshot snapshot --data data \
  --category bag0 --download
python -m pip install -r snapshot/online/requirements.txt
export CUDA_VISIBLE_DEVICES=0 RENDER_GPU=0
export PYTHONPATH="$PWD/examples:$PWD/snapshot/online"
python scripts/evaluate_active.py --category bag0 --mode online \
  --policy active_plugins:TwoLook --detector active_plugins:Edges \
  --limit 2 --max-views 4 --max-attempts 8 --spp 4 \
  --max-distance-m 3 --max-rotation-rad 10 --max-joint-rad 10 --max-time-s 10 \
  --out outputs/online-TwoLook-Edges
```

For an existing local snapshot, omit `--download` and point `--snapshot` and the simulator paths to your copy. Use the matching [simulator release](https://huggingface.co/datasets/jiang-cc/RoboIAD-40/blob/main/online/README.md) with `sapien_motion.py`. The preparer checks selected archives against the respective manifests and extracts the files below.

```text
snapshot/offline/shards/bag0.tar
snapshot/online/{sapien_online.py,sapien_motion.py,scene_assets.py,...}
snapshot/online/geometry/bag0.tar.gz
snapshot/online/objects/bag0/scene.json
data/bag0/{manifest.json,frames.json,transforms_train.json,transforms_test.json,...}
```

The [plugin example](../examples/active_plugins.py) runs in either backend. It stops after two successful views. Contrast and Edges are interface examples. The official Inspector adapter additionally needs [model setup](REPRODUCE.md#run-the-examples), CUDA and `--detector inspector --silhouette`. No released model is required for a standalone RGB detector. Set `--category all` to evaluate all extracted categories in separate processes, or prepare just one to start. Use 48 spp and omit `--limit` for full splits. A low-spp smoke run does not estimate paper performance.

## Compare two policies

With the recorded example prepared, run the two built-in controllers on identical test instances. These use the same detector and four-view budget. The fixed policy queries cameras in order. The adaptive policy reserves its last view for the nearest unused camera to the highest-scoring observation.

```bash
for policy in fixed adaptive
do
  python scripts/evaluate_active.py --category bag0 --mode recorded \
    --policy "$policy" --detector active_plugins:Edges --seed 0 \
    --max-views 4 --max-attempts 8 --out "outputs/$policy"
done
```

Compare `object_auroc`, `pix_ap_top1`, `pix_ap_pooled` and `n_unscored` in each `bag0.json`. To compare detectors on identical images, hold `--policy fixed` and vary `--detector`. To study a controller and detector together, report the pair. An adaptive policy may choose different images when the detector changes.

## Plugin contract

The [typed definitions](../roboiad/active/api.py) use structural protocols. A plugin entry `module:factory` must be importable and return an instance without arguments. Reuse weights across trials and clear all trial state in reset.

```python
from roboiad.active import Action, Budget, Prediction, evaluate

class Controller:
    def reset(self, context):
        self.menu = iter(range(len(context.poses)))

    def act(self, history, remaining):
        return next((Action(i) for i in self.menu), None)

class Detector:
    def reset(self, context):
        pass

    def predict(self, observation):
        heat = observation.rgb.std(axis=2)
        return Prediction(score=float(heat.mean()), heatmap=heat)

report = evaluate("data/bag0", Controller(), Detector(), mode="recorded",
                  budget=Budget(views=3, attempts=6), limit=2)
```

| Record | Meaning |
| --- | --- |
| Context | Category, per-trial seed, initial intrinsics K, 48 training camera poses, backend, silhouette permission. Online also exposes initial seven arm angles and their lower/upper limits. |
| Action | A zero-based camera index. Online also accepts a 4 × 4 OpenGL camera-to-world matrix in metres or a vector of seven absolute Panda joint positions in radians. Fingers remain fixed. Set refine=True for local verification. Returning None stops without spending an attempt. |
| Step | Status, submitted action, remaining budget and, on success, an observation and prediction. The history tuple includes rejected actions. |
| Observation | Read-only uint8 H × W × 3 RGB, K in pixels, requested and achieved camera-to-world transforms, optional seven actual joint positions. Simulator product silhouette is an opt-in privileged input. |
| Prediction | Finite score, higher for more anomalous. Optional finite original-frame H × W heatmap and optional calibrated score z. Consistently provide maps or omit them for the entire run. |

OpenGL uses right, up and backward axes. For a world-aligned reference bank the OpenCV world-to-camera matrix is `inv(c2w @ diag(1,-1,-1,1))`. The generic Inspector adapter uses achieved poses. The historical runner uses commanded poses.

The trusted evaluator owns the backend, instance selection and truth. It calls `ActiveEnv.reset(trial, seed)`, then `step(action)` until `done` is set. It never supplies the simulator, trial name, labels, GT visibility, image paths or future RGB frames to plugins. Recorded mode only opens selected frames and rejects repeated indices. Plugins run in the same Python process. This API separates data by convention and explicit fields, without sandboxing arbitrary code. Run untrusted submissions in a separate isolation system.

## Budgets and motion

| Flag | Unit and accounting |
| --- | --- |
| --max-views | Accepted frames. Default 16 in the plugin runner. |
| --max-attempts | All requests, including invalid actions and failures. Default 48. |
| --max-distance-m | Accumulated wrist camera path length in metres. |
| --max-rotation-rad | Sum of incremental camera SO(3) angles in radians. |
| --max-joint-rad | Sum over segments of maximum absolute per-joint angular travel. |
| --max-time-s | Modeled seconds. Each sample interval costs the maximum of translation / 0.5 m/s, rotation / 2 rad/s and joint travel / 2 rad/s. A successful view adds 0.1 s capture and 0.3 s inference. |
| --joint-step-rad | Maximum per-joint sample spacing. Default 0.04 rad, accepted range 0.001 to 0.1. At least 12 intervals per move. |

Motion caps are optional and online only. Travel starts at HOME for each object, includes the first move and ends at the final accepted pose. There is no return-to-home charge. Rejections spend one attempt, preserve arm position and invalidate the observation. Other IK branches may still be checked for the same action. A remaining budget too small for one capture plus inference terminates immediately. Insufficient travel budget for one proposal allows a shorter alternative. Wall time, rejected planning work and class preparation are separate from the modeled cap.

For direct simulator use, pass `limits=sapien_motion.MotionLimits(...)` to `OnlineCell.render_at` or `render_joints`. The trusted caller updates the remaining allowance after each success. The public runners handle this bookkeeping. Omitting limits on the low-level pose renderer keeps the original IK-only behavior. Always check the success flag. Inspect `last_motion` for branch rejections, path samples, costs and joint endpoints. Failure clears `last_mask`, `last_pose` and `last_pose_err`. Reading `object_mask()` without a current frame raises an error.

The simulator checks finite rigid poses, workspace bounds, IK, URDF joint bounds, sampled contacts, endpoint FK error and budgets. It uses straight joint interpolation, the enabled robot and factory collision shapes, a conservative product bounding box and a camera-head sphere. Missing factory collision geometry fails closed. Rejection statuses include invalid_action, out_of_workspace, ik_failure, joint_limits, invalid_start, collision, pose_error and budget_* . Recorded actions may also return menu_only or repeated_view. Episode stops include policy_stop, attempt_limit, view_limit and time_limit.

These checks apply only to simulated samples. Contacts between samples, visual-only geometry, joint dynamics, acceleration and torque limits are outside the checks. No hardware commands or continuous-path safety certification are provided.

## Metrics and reproducibility

- The CLI writes one JSON report and one evaluation-only NPZ per category. Use separate output directories per experiment. The JSON includes settings, per-attempt outcomes, poses, costs, elapsed times, scores, counts and stop reasons. Undefined metrics are null. Episodes without scored views remain in the report. Compare failure counts together with AUROC on scored instances.
- Object scoring uses maximum raw score by default. Use `--rank z` for calibrated detectors. With `--readout verified`, all refinement scores must refer to the strongest coverage view. The median of that neighborhood replaces its coverage score before taking the object maximum. Top-1 localization always selects the highest original ranking score before this replacement, with first-acquired tie breaking.
- Pixel AP includes defective objects only. Hidden defects contribute empty masks. Top-1 pools one selected map per object. Pooled AP uses every acquired map. The separate refine-visible statistic is a diagnostic using GT visibility. A score-only detector receives null pixel metrics. The NPZ contains paired fields, masks, object indices and ranks for recomputing AP. Keep these files outside plugin inputs.
- Generic maps use the entire frame resized to 56 × 56. With `--shared-box`, the evaluator needs category models and projects full-frame maps into the reference crop. An out-of-frame template can invalidate that protocol. Report the exact coordinate system, input privileges, ranking, calibration, camera budget, class counts and acquisition backend. Full-frame numbers cannot be compared directly to the paper's shared-box table. The multi-category report averages each available metric over categories and records its denominator.
- For the original calibrated pipeline, `python free_explore.py --cls bag0 --spp 4 --limit 1` now checks test-time paths. Use `--paper-ik` only for historical IK-only replay. This mode disallows motion caps and preserves the original timing assumptions. Template calibration is a separate preparation computation. Only the three demo categories have bundled weights. A custom matching bank can be supplied via `--model-root`.
- `free_explore.py --cls bag0 --prepare-only` exports a training plan under outputs/eval. Pass its plan_setcover_bag0.json to `--policy coverage --plan FILE` to reuse the coverage tour and local refinement sequence with another detector. The plugin follows training coordinates. The calibrated runner additionally uses the simulator center and normal score calibration. Changing weights, renderer, geometry, calibration or planner inputs invalidates the precompute cache.
- The calibrated runner follows the corrected historical crop protocol. Resize the shared 490-pixel canvas to 448, center-crop to 392, then evaluate at 56 × 56 with GT threshold 40 and the historical float16 map precision. It ranks by z, with missing z last. The 40-class paper aggregate uses the historical bank and cannot be reconstructed with the three demo checkpoints alone.

Run `python -m unittest discover -s tests -v` for unit tests. Set `ROBOIAD_TEST_SIM=1` and `ROBOIAD_DATA` to the directory containing bag0 to include the live GPU integration checks.
