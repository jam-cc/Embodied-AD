# Reproduce Embodied-AD

Use the [active inspection API](ACTIVE_API.md) for independent controllers and detectors on recorded or simulated observations. For a trained Embodied-AD example, start here. The released models cover `bag0`, `bottle3` and `bowl5` with supplied poses. The full 40-category model bank and passive registration module are outside this release.

## Run the examples

Use Python 3.10 on Linux. Create a virtual environment. For live rendering use a CUDA-enabled PyTorch build matching your local CUDA toolkit, a C++ compiler and Ninja. The tested CUDA build uses PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 12.4.

From [hull-v1 Releases](https://github.com/jam-cc/Embodied-AD/releases/tag/hull-v1), download `backbone-dinov2-vitb14-reg4.tar` and `hull-v1-bag0.tar`, including the corresponding `.sha256` files. Run the following in the checkout root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c backbone-dinov2-vitb14-reg4.tar.sha256 hull-v1-bag0.tar.sha256
tar -xf backbone-dinov2-vitb14-reg4.tar
tar -xf hull-v1-bag0.tar
python scripts/smoke_test.py --device cpu --cached-references --case examples/bag0/normal/case.json
```

For all six fixtures, extract the other two category archives or use the original `roboiad-hull-v1.tar` and its checksum. Run the full checks with the CUDA environment.

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_test.py
```

Generate a single anomaly map and score with the following command.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer.py --case examples/bag0/anomaly/case.json --out outputs/bag0_anomaly
```

## Score an offline category

Extract a category shard. The evaluator uses calibrated poses, the top-three view-score mean per object, and pooled pixel AP over defective views with nonempty masks after canonicalization. Image-level labels follow defect visibility: a view is anomalous only when its full-resolution grayscale ground-truth mask has a pixel above 40, so views of a defective object that do not show the defect count as normal. Object labels come from the instance. The released training foreground archives do not contain test foreground masks. Use your own silhouette PNGs with `--foreground-root`, matching the category-relative `test/` paths. To use presegmented RGB on white, use `--white-composites`. For a background-present diagnostic, use `--raw-rgb`.

```bash
python -m pip install scikit-learn
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_offline.py \
  --category-dir data/bag0 --foreground-root foreground/bag0 --out outputs/offline_bag0.json
```

This command evaluates the release with known poses. The paper's passive protocol includes estimated pose registration.

## Run an online episode

For the calibrated Embodied-AD pipeline, install the backbone and category model as above. Follow [online setup](ACTIVE_API.md#online-control) through simulator installation and data preparation, including the Panda URDF. Use the same shell and GPU selection. The runner uses training camera geometry and the test instance list from the offline shard, then acquires fresh wrist images and privileged silhouettes in SAPIEN.

```bash
python -m pip install -r requirements-online.txt
export PYTHONPATH="$PWD/snapshot/online"
export ROBOIAD_DATA="$PWD/data"
python free_explore.py --cls bag0 --spp 4 --limit 1
```

For the whole test category, omit `--limit` and use the default 48 samples per pixel. A single instance cannot estimate AUROC. Outputs and fingerprinted calibration caches live in `outputs/eval`. The runner checks sampled motion by default. Only use `--paper-ik` for historical simulation replay. It disables the additional path checks and cannot be combined with motion caps. See [budget accounting and limitations](ACTIVE_API.md#budgets-and-motion).

## Train from normal data

Extract `offline/foreground/bag0.tar` into the same `data/` directory. Use a separate model directory to preserve the downloaded checkpoints. The example uses SH degree 1 for bag0. See [the category-specific SH degrees](../hull_sh_degrees.json) for other categories.

```bash
python scripts/prepare_category.py data/bag0
for t in template0 template1 template2 template3
do
  python scripts/build_reference.py --dataset data/bag0/captures.json --template "$t" --models outputs/models --sh-degree 1
done
python scripts/train_detector.py --dataset data/bag0/captures.json --models outputs/models
```

For a new category, follow the [capture manifest contract](../GUIDE.md#prepare-normal-captures). The reference builder also supports `--hull-only` for a CPU geometry check and `--iters 1` to validate the optimizer setup. The detector can start from `--initial-checkpoint models/bag0/detector.pt`. Its frozen feature cache is stored in CPU memory and grows with the number of frames.

Estimate an empirical image-level threshold on held-out normal data.

```bash
python scripts/calibrate_threshold.py --normal-scores normal_validation_scores.json
```
