"""Evaluate interchangeable controllers/detectors on extracted RoboIAD-40 categories."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roboiad.active import Budget, evaluate
from roboiad.active.metrics import macro
from roboiad.active.plugins import Adaptive, Contrast, Coverage, Fixed, InspectorDetector


def plugin(name, builtins):
    if name in builtins:
        return builtins[name]()
    module, sep, factory = name.partition(":")
    if not sep:
        raise ValueError("Choose a built-in or module:factory")
    return getattr(importlib.import_module(module), factory)()


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT/"data")
    ap.add_argument("--category", required=True, help="Category identifier or all extracted categories")
    ap.add_argument("--mode", choices=["recorded", "online"], default="online")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--policy", default="adaptive", help="fixed, adaptive, coverage or module:factory")
    ap.add_argument("--plan", type=Path, help="Training-side plan exported by free_explore.py")
    ap.add_argument("--detector", default="contrast", help="contrast, inspector or module:factory")
    ap.add_argument("--model-root", type=Path, default=ROOT)
    ap.add_argument("--silhouette", action="store_true")
    ap.add_argument("--shared-box", action="store_true",
                    help="Project predicted maps into reference crops using the category models")
    ap.add_argument("--rank", choices=["s_raw", "z"], default="s_raw")
    ap.add_argument("--readout", choices=["max", "verified"], default="max")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spp", type=int, default=48)
    ap.add_argument("--max-views", type=int, default=16)
    ap.add_argument("--max-attempts", type=int, default=48)
    ap.add_argument("--joint-step-rad", type=float, default=0.04)
    for unit in ("distance-m", "rotation-rad", "joint-rad", "time-s"):
        ap.add_argument("--max-" + unit, type=float)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.category == "all":
        categories = sorted(f.parent.name for f in args.data.glob("*/manifest.json"))
        if not categories:
            ap.error("No extracted categories found")
        results = []
        for category in categories:
            # SAPIEN latches focus on first use. Never share a process across categories.
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--category", category], check=True)
            result = json.loads((args.out/(category + ".json")).read_text())
            del result["episodes"]
            results.append(result)
        save(args.out/"summary.json", dict(**macro(results), categories=results))
        return
    budget = Budget(args.max_views, args.max_attempts, args.max_distance_m,
                    args.max_rotation_rad, args.max_joint_rad, args.max_time_s)
    policy = plugin(args.policy, {"fixed": Fixed, "adaptive": Adaptive, "coverage": lambda: Coverage(args.plan, args.rank)})
    detector = plugin(args.detector, {"contrast": Contrast,
                                      "inspector": lambda: InspectorDetector(args.model_root)})
    result = evaluate(args.data/args.category, policy, detector, mode=args.mode, budget=budget,
                      seed=args.seed, limit=args.limit, spp=args.spp, silhouette=args.silhouette,
                      joint_step_rad=args.joint_step_rad, rank=args.rank, readout=args.readout,
                      reference_root=args.model_root if args.shared_box else None,
                      archive=args.out/(args.category + ".npz"))
    result.update(policy=args.policy, detector=args.detector)
    if args.policy == "coverage":
        result["plan_signature"] = policy.plan["signature"]
    save(args.out/(args.category + ".json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, allow_nan=False))


if __name__ == "__main__":
    main()
