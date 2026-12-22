"""Selectively fetch or unpack one category from a RoboIAD-40 snapshot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image


def check(root, names):
    sums = dict((k, h) for h, k in (line.split("  ", 1) for line in
                                    (root / "SHA256SUMS").read_text().splitlines() if line.strip()))
    for name in names:
        digest = sha256()
        with (root/name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != sums[name]:
            raise ValueError(f"Checksum mismatch for {name}")


def extract(archive, dest, category):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for t in tar:
            parts = Path(t.name).parts
            if (not parts or parts[0] != category or ".." in parts or not (t.isfile() or t.isdir())
                    or not (dest/t.name).resolve().is_relative_to(dest.resolve())):
                raise ValueError(f"Unexpected archive entry {t.name}")
            if t.isdir():
                continue
            path = dest/t.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(t) as f:
                payload = f.read()
            if path.exists():
                if path.read_bytes() != payload:
                    raise FileExistsError(f"Refusing to overwrite different file {path}")
            else:
                path.write_bytes(payload)


def inspect_pair(root):
    frames = json.loads((root/"frames.json").read_text())
    examples = {}
    for row in frames:
        if row["asset_type"] != "defect":
            continue
        path = Path(row["file_path"] + ".png")
        mask = root/"ground_truth"/Path(*path.parts[1:])
        pixels = int((np.asarray(Image.open(mask).convert("L")) > 40).sum())
        pair = examples.setdefault(row["instance"], {})
        pair.setdefault(bool(pixels), dict(rgb=str(root/path), mask=str(mask), view=row["view"],
                                          defect_pixels=pixels, image_label=int(pixels > 0)))
        if len(pair) == 2:
            return dict(instance=row["instance"], object_label=1, hidden=pair[False], visible=pair[True])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--category", default="bag0")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--recorded-only", action="store_true")
    args = ap.parse_args()
    cat = args.category
    if not cat.isalnum():
        ap.error("Expected a category such as bag0")
    root = args.snapshot.resolve()
    shard, geometry = f"shards/{cat}.tar", f"geometry/{cat}.tar.gz"
    if args.download:
        from huggingface_hub import snapshot_download
        paths = ["offline/SHA256SUMS", "offline/" + shard]
        if not args.recorded_only:
            paths += ["online/" + name for name in
                      ("SHA256SUMS", "*.py", "*.glb", "requirements.txt", "textures/**", geometry)]
        snapshot_download("jiang-cc/RoboIAD-40", repo_type="dataset", local_dir=root, allow_patterns=paths)
    check(root/"offline", [shard])
    extract(root/"offline"/shard, args.data, cat)
    if not args.recorded_only:
        sim = root/"online"
        needed = [line.split("  ", 1)[1] for line in (sim/"SHA256SUMS").read_text().splitlines() if line.strip()]
        check(sim, [n for n in needed if n == geometry or n.startswith("textures/")
                    or n.endswith((".py", ".glb", "requirements.txt"))])
        extract(sim/geometry, sim/"objects", cat)
        print("Simulator import directory:", sim)
    print(json.dumps(inspect_pair(args.data/cat), indent=2))


if __name__ == "__main__":
    main()
