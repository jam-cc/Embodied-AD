"""Run a category on held-out instances. No test identifiers in plugin callbacks."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from .api import Budget, Context
from .env import ActiveEnv, COSTS, Recorded, Online, frozen
from .metrics import Localization, ReferenceCrop, object_metrics
from ..geometry import validate_pose, validate_intrinsics
from ..readout import active_readout


def load_category(root, mode, silhouette, spp, joint_step_rad):
    manifest = json.loads((root / "manifest.json").read_text())
    rows = json.loads((root / "frames.json").read_text())
    menu = sorted((f for f in rows if f["instance"] == manifest["train_good_instances"][0]),
                  key=lambda f: f["view"])
    if [r["view"] for r in menu] != list(range(48)):
        raise ValueError("Expected training camera menu 0..47")
    context = Context(manifest["category"], 0, frozen(validate_intrinsics(menu[0]["camera_K"])),
                      tuple(frozen(validate_pose(r["transform_matrix"])) for r in menu),
                      mode, silhouette)
    if mode == "recorded":
        if silhouette:
            raise ValueError("Recorded test frames have no product silhouettes")
        backend = Recorded(root, rows, context)
    elif mode == "online":
        from sapien_online import OnlineCell
        from scene_assets import scene
        online = scene(context.category)
        for split in ("train_good_instances", "positive_instances", "defect_instances"):
            if sorted(online[split]) != sorted(manifest[split]):
                raise ValueError("Online/offline split mismatch: " + split)
        backend = Online(OnlineCell(spp=spp), context, joint_step_rad)
    else:
        raise ValueError("Unknown acquisition mode")
    trials = [(x, False) for x in manifest["positive_instances"]]
    trials += [(x, True) for x in manifest["defect_instances"]]
    return backend, trials


def evaluate(category_dir, policy, detector, *, mode="online", budget=Budget(),
             seed=0, limit=0, spp=48, silhouette=False, joint_step_rad=0.04,
             rank="s_raw", readout="max", archive=None, reference_root=None):
    """One category per renderer process. Returns a JSON-compatible evaluator report."""
    import cv2
    if limit < 0 or spp < 1 or rank not in ("s_raw", "z") or readout not in ("max", "verified"):
        raise ValueError("Invalid evaluation settings")
    if mode == "recorded" and any(getattr(budget, k) is not None for k in COSTS):
        raise ValueError("Recorded mode supports attempts/views only")
    backend, trials = load_category(Path(category_dir), mode, silhouette, spp, joint_step_rad)
    env = ActiveEnv(backend, detector, budget)
    np.random.default_rng(seed).shuffle(trials)
    project = ReferenceCrop(backend.context.category, reference_root) if reference_root else None
    localization = Localization("shared_box_56" if project else "full_frame_56")
    episodes = []
    map_mode = None
    for i, trial in enumerate(trials[:limit or None]):
        inst, label = trial
        start = perf_counter()
        context = env.reset(trial, seed+i)
        policy.reset(context)
        views = []
        while not env.done:
            step = env.step(policy.act(tuple(env.history), env.remaining))
            if step is None or step.prediction is None:
                continue
            p = step.prediction
            if rank == "z" and p.z is None:
                raise ValueError("Every acquired view must provide z for calibrated ranking")
            if map_mode is None:
                map_mode = p.heatmap is not None
            if map_mode != (p.heatmap is not None):
                raise ValueError("Detector must consistently emit maps or scores only")
            view = env.trace[-1]
            views.append(view)
            if map_mode and label:
                pair = (project(step.observation, p.heatmap, backend.truth) if project else
                        (cv2.resize(p.heatmap, (56, 56), interpolation=cv2.INTER_AREA),
                         cv2.resize((backend.truth > 40).astype(np.float32), (56, 56),
                                    interpolation=cv2.INTER_AREA) > 0))
                localization.add(i, view, pair)
        scores = [v[rank] for v in views]
        if readout == "verified":
            seen_refine = False
            has_coverage = False
            for v in views:
                if v["refine"]:
                    if not has_coverage:
                        raise ValueError("Verified readout requires at least one coverage view before refinement")
                    seen_refine = True
                else:
                    if seen_refine:
                        raise ValueError("Verified readout requires coverage views to precede all refinement views")
                    has_coverage = True
            score, _ = active_readout([dict(pose=j, z=v[rank], refine=v["refine"])
                                      for j, v in enumerate(views)])
        else:
            score = max(scores, default=None)
        episodes.append(dict(instance=inst, label=int(label), score=score, views=len(views),
                             attempts=len(env.trace), stop=env.done, trace=env.trace,
                             top1=int(np.argmax(scores)) if scores else None,
                             elapsed_s=perf_counter()-start,
                             cost={k: sum(v["cost"][k] for v in views) for k in COSTS}
                             if mode == "online" else None))
    if not episodes:
        raise ValueError("No test instances in category")
    outcomes = {}
    for episode in episodes:
        for request in episode["trace"]:
            status = request["status"]
            outcomes[status] = outcomes.get(status, 0) + 1
    return dict(category=backend.context.category, mode=mode, budget=asdict(budget),
                request_outcomes=outcomes,
                mean_cost={k: float(np.mean([e["cost"][k] for e in episodes])) for k in COSTS}
                if mode == "online" else None,
                seed=seed, readout=readout, silhouette=silhouette,
                spp=spp if mode == "online" else None,
                motion=asdict(backend.limits) if mode == "online" else None,
                n=len(episodes), n_available=len(trials), n_empty=sum(not e["views"] for e in episodes),
                n_defective=sum(e["label"] for e in episodes),
                mean_views=float(np.mean([e["views"] for e in episodes])),
                mean_attempts=float(np.mean([e["attempts"] for e in episodes])),
                **object_metrics([e["label"] for e in episodes], [e["score"] for e in episodes]),
                **localization.finish(rank, archive), episodes=episodes)
