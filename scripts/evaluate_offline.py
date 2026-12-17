"""Evaluate a RoboIAD-40 offline shard with the released known-pose detector."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MASK_THRESHOLD = 40  # grayscale value above which a ground-truth mask pixel counts as defect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category-dir", type=Path, required=True, help="Extracted category containing frames.json")
    parser.add_argument("--model-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Directory containing models/ and weights/")
    foreground = parser.add_mutually_exclusive_group(required=True)
    foreground.add_argument("--foreground-root", type=Path, help="Product silhouette PNGs mirroring the test paths")
    foreground.add_argument("--white-composites", type=Path, help="Presegmented RGB on white, mirroring the test paths")
    foreground.add_argument("--raw-rgb", action="store_true", help="Use full RGB without foreground segmentation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import numpy as np
    from PIL import Image
    from sklearn.metrics import average_precision_score, roc_auc_score
    from torchvision.transforms import CenterCrop, Resize

    from roboiad.geometry import crop_rect
    from roboiad.model import CROP, IMAGE_SIZE
    from roboiad.runtime import Inspector, object_score

    root = args.category_dir
    manifest = json.loads((root / "manifest.json").read_text())
    category = manifest["category"]
    frames = [(Path(row["file_path"]), row) for row in json.loads((root / "frames.json").read_text())
              if Path(row["file_path"]).parts[0] == "test"]

    inspector = Inspector(category, root=args.model_root, device=args.device)
    object_view_scores = defaultdict(list)
    object_labels, image_labels, image_scores = {}, [], []
    pixel_labels, pixel_scores = [], []
    excluded_empty_masks = 0
    resize, center_crop = Resize(IMAGE_SIZE), CenterCrop(CROP)
    for index, (stem, frame) in enumerate(frames, start=1):
        rel = stem.with_suffix(".png")
        _, defect_type, instance, _ = rel.parts
        pose = np.asarray(frame["transform_matrix"])
        rgb = Image.open(root / rel).convert("RGB")
        if args.foreground_root:
            silhouette = np.asarray(Image.open(args.foreground_root / rel).convert("L"))
        elif args.white_composites:
            rgb = Image.open(args.white_composites / rel).convert("RGB")
            silhouette = np.any(np.asarray(rgb) != 255, axis=2)
        else:
            silhouette = np.ones((rgb.height, rgb.width), dtype=bool)
        world_to_camera = np.linalg.inv(pose @ np.diag([1, -1, -1, 1]))
        result = inspector.inspect(rgb, silhouette, frame["camera_K"], world_to_camera)
        label = int(defect_type != "good")
        key = (defect_type, instance)
        object_labels[key] = label
        object_view_scores[key].append(result["image_score"])
        image_label = 0
        if label:
            gt = Image.open(root / "ground_truth" / Path(*rel.parts[1:])).convert("RGB")
            image_label = int((np.asarray(gt.convert("L")) > MASK_THRESHOLD).any())
            gt_crop = crop_rect(gt, *result["crop_box"], bg=(0, 0, 0))
            gt_binary = (np.asarray(center_crop(resize(gt_crop)).convert("L")) > MASK_THRESHOLD).astype(np.uint8)
            localized = result["canonical_map"]
            height, width = localized.shape
            gt_map = cv2.resize(gt_binary, (width, height), interpolation=cv2.INTER_NEAREST)
            if gt_map.any():
                pixel_labels.append(gt_map.ravel())
                pixel_scores.append(localized.ravel())
            else:
                excluded_empty_masks += 1
        image_labels.append(image_label)
        image_scores.append(result["image_score"])
        if index % 100 == 0:
            print(f"{category}: {index}/{len(frames)} frames", flush=True)

    def auc(labels, scores):
        return float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None

    results = {
        "category": category, "pose_protocol": "known calibrated simulator poses",
        "image_label_protocol": "a view is anomalous when its full-resolution grayscale ground-truth mask has a pixel above 40; "
                                "views of normal objects and views whose defect is not visible are normal",
        "object_readout": "mean of highest three view scores",
        "foreground": "provided masks" if args.foreground_root else
                      ("provided white-background composites" if args.white_composites else "raw RGB"),
        "pixel_ap_protocol": "pooled pixels from anomalous views with nonempty canonical ground truth",
        "n_views": len(image_scores), "n_anomalous_views": int(sum(image_labels)),
        "n_objects": len(object_view_scores),
        "n_pixel_views": len(pixel_scores), "n_excluded_empty_mask_views": excluded_empty_masks,
        "obj_auroc": auc(list(object_labels.values()), [object_score(object_view_scores[key]) for key in object_labels]),
        "img_auroc": auc(image_labels, image_scores),
        "img_ap": float(average_precision_score(image_labels, image_scores)) if any(image_labels) else None,
        "pix_ap": float(average_precision_score(np.concatenate(pixel_labels),
                                               np.concatenate(pixel_scores))) if pixel_scores else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
