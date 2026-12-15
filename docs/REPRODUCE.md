# Reproduce Embodied-AD

This page covers fixture inference, an online inspection episode, and training on normal captures.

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
