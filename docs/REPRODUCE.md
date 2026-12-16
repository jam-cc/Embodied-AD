# Reproduce Embodied-AD

This page covers fixture inference, an online inspection episode, and training on normal captures.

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
python scripts/verify_bundle.py --categories bag0
python scripts/check_env.py --device cpu --categories bag0
python scripts/smoke_test.py --device cpu --cached-references --case examples/bag0/normal/case.json
```

For all six fixtures, extract the other two category archives or use the original `roboiad-hull-v1.tar` and its checksum. Run the full checks with the CUDA environment.

```bash
python scripts/verify_bundle.py
python -m unittest discover -s tests -v
python scripts/check_env.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 python scripts/smoke_test.py
```

For a single anomaly map and score, run:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer.py --case examples/bag0/anomaly/case.json --out outputs/bag0_anomaly
```

## Score an offline category

Extract a category shard. The evaluator uses calibrated poses, the top-three view-score mean per object, and pooled pixel AP over defective views with nonempty masks after canonicalization. The released training foreground archives do not contain test foreground masks. Use your own silhouette PNGs with `--foreground-root`, matching the category-relative `test/` paths. To use presegmented RGB on white, use `--white-composites`. For a background-present diagnostic, use `--raw-rgb`.

```bash
python -m pip install scikit-learn
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_offline.py \
  --category-dir data/bag0 --foreground-root foreground/bag0 --out outputs/offline_bag0.json
```

This command evaluates the release with known poses. The paper's passive protocol includes estimated pose registration.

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

Extract `offline/foreground/bag0.tar` into the same `data/` directory. Use a separate model directory to preserve the downloaded checkpoints. The example uses SH degree 1 for bag0. See [the category-specific SH degrees](../hull_sh_degrees.json) for other categories.

```bash
python scripts/prepare_category.py data/bag0
for t in template0 template1 template2 template3
do
  python scripts/build_reference.py --dataset data/bag0/captures.json --template "$t" --models outputs/models --sh-degree 1
done
python scripts/train_detector.py --dataset data/bag0/captures.json --models outputs/models
```

For a CPU geometry check, add `--hull-only` to the reference command. Training requires CUDA and the shared backbone. The packaged recipe supports adaptation and has not been verified to reproduce every original training metric.

For a new category, follow the [capture manifest contract](../GUIDE.md#prepare-normal-captures). The reference builder also supports `--hull-only` for a CPU geometry check and `--iters 1` to validate the optimizer setup. The detector can start from `--initial-checkpoint models/bag0/detector.pt`. Its frozen feature cache is stored in CPU memory and grows with the number of frames.

Estimate an empirical image-level threshold on held-out normal data.

```bash
python scripts/calibrate_threshold.py --normal-scores normal_validation_scores.json
```
