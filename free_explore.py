#!/usr/bin/env python3
"""Run an online RoboIAD-40 inspection episode in SAPIEN.

Build a reachable viewpoint pool and coverage plan from normal templates.
Acquire and score wrist views, then acquire up to two views near the most
suspicious coverage pose. Calibrate scores against normal views at each pose.
Replace the suspect score with the median of its score and the refinement
scores, then use the maximum coverage score for the object decision.

The modeled inspection time uses 0.1 s per capture, 0.3 s per inference and
arm travel at 2.0 rad/s. Measured rendering and scoring are reported separately.
"""
from pathlib import Path
import os, sys, math, json, argparse, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from roboiad import model as RD
from roboiad.runtime import Inspector
from roboiad.readout import active_readout
from roboiad.timing import ANG_SPEED, T_CAPTURE, T_INFER, modeled_inspection_time
from roboiad.metrics import cal_anomaly_maps, get_gaussian_kernel
from roboiad.geometry import shared_crop as fixbox_union
from roboiad.active import Budget
from roboiad.active.poses import lookat_c2w_gl, refine_pose
from roboiad.active.env import consume, COSTS
from roboiad.active.cache import fingerprint, load_cache
from roboiad.active.metrics import Localization, paper_pair, object_metrics
from dataclasses import asdict, replace

ROOT = Path(__file__).resolve().parent
DATA = os.environ.get("ROBOIAD_DATA", str(ROOT / "data"))
CROP = RD.CROP
GLGL = np.diag([1., -1, -1, 1])
OUTD = ROOT / "outputs" / "eval"

def render_w2c(p, w2c, K, W, H, dev, bg=1.0):
    from gsplat import rasterization
    means=p["means"]; quats=F.normalize(p["quats"],dim=-1); scales=torch.exp(p["scales"])
    opac=torch.sigmoid(p["opacities"]); cols=p["colors"]
    shd=int(round(cols.shape[1]**0.5))-1 if cols.dim()>=3 and cols.shape[1]>1 else 0  # Infer SH degree from the number of coefficients
    bgt=torch.full((3,),bg,device=dev)
    rc,_,_=rasterization(means,quats,scales,opac,cols,w2c[None].to(dev),K[None].to(dev),
        W,H,render_mode="RGB",packed=False,sh_degree=shd,backgrounds=bgt[None])
    return rc[0].clamp(0,1)

def mask_of(pil,thr=42):
    return (255-np.asarray(pil.convert("RGB")).astype(np.int16)).sum(2)>thr

SD_FLOOR = 0.005                     # Minimum normal-score standard deviation
DEFL = [12., 18., 24., 8., 30.]      # Refinement angles in degrees, in order
SLOTS = [(+1., DEFL), (-1., DEFL)]
REFNULL_DEG = DEFL[0]                # offline refine-null table is built at +/- first rung


# ---------------------------------------------------------------- geometry utils
def fib_dome(n, el_min_deg=8.0, el_max_deg=82.0):
    """~equal-solid-angle dome directions ."""
    zmin, zmax = np.sin(np.radians(el_min_deg)), np.sin(np.radians(el_max_deg))
    ga = np.pi * (3.0 - np.sqrt(5.0))
    out = []
    for i in range(n):
        z = zmin + (zmax - zmin) * (i + 0.5) / n
        r = np.sqrt(max(0.0, 1.0 - z * z)); th = ga * i
        out.append([r * np.cos(th), r * np.sin(th), z])
    return np.array(out)


def estimate_radius(cls):
    """Mean dome radius from transforms_test CAMERA GEOMETRY only: per-instance
    least-squares intersection of the 48 optical axes -> mean distance."""
    tj = json.load(open(f"{DATA}/{cls}/transforms_test.json"))
    per = {}
    for fr in tj["frames"]:
        parts = fr["file_path"].lstrip("./").split("/")
        per.setdefault("/".join(parts[1:-1]), []).append(np.array(fr["transform_matrix"]))
    rads = []
    for inst, Ts in per.items():
        P = np.array([T[:3, 3] for T in Ts])
        F = np.array([-T[:3, 2] for T in Ts])          # OpenGL forward = -back col
        A = np.zeros((3, 3)); b = np.zeros(3)
        for p, f in zip(P, F):
            M = np.eye(3) - np.outer(f, f); A += M; b += M @ p
        c = np.linalg.solve(A, b)
        rads.append(float(np.linalg.norm(P - c, axis=1).mean()))
    return float(np.mean(rads)), tj


def angdist(dirs):
    u = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9)
    return np.arccos(np.clip(u @ u.T, -1, 1))


def greedy_cover(q, tgt):
    """setcover_subset.greedy_cover verbatim (binary q, deterministic)."""
    NV, NA = q.shape
    coverable = q.sum(0) >= 1
    need = int(np.ceil(tgt * coverable.sum()))
    covered = np.zeros(NA, bool); picked = []
    while covered[coverable].sum() < need and len(picked) < NV:
        gain = (q[:, coverable & ~covered] > 0).sum(1)
        gain[picked] = -1
        v = int(np.argmax(gain))
        if gain[v] <= 0: break
        picked.append(v); covered |= q[v] > 0
    return picked, float(covered[coverable].mean()), int(coverable.sum())


def nn_tour(D, subset, start_dir_idx):
    """Greedy NN tour over subset (local indices into D); returns order + motion rad."""
    left = set(subset)
    cur = start_dir_idx; order = [cur]; left.discard(cur); dist = 0.0
    while left:
        nx = min(left, key=lambda v: D[cur, v])
        dist += float(D[cur, nx]); cur = nx; order.append(nx); left.discard(nx)
    return order, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, help="Extracted class with matching Inspector weights")
    ap.add_argument("--model-root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--max-views", type=int, default=64)
    ap.add_argument("--max-attempts", type=int, default=128)
    ap.add_argument("--joint-step-rad", type=float, default=0.04)
    for unit in ("distance-m", "rotation-rad", "joint-rad", "time-s"):
        ap.add_argument("--max-" + unit, type=float)
    ap.add_argument("--paper-ik", action="store_true",
                    help="Historical pose queries only. Disables sampled path checks for parity.")
    ap.add_argument("--prepare-only", action="store_true", help="Write a reusable coverage plan and exit")
    ap.add_argument("--spp", type=int, default=48)
    ap.add_argument("--ndirs", type=int, default=60)
    ap.add_argument("--cover", type=float, default=0.97)
    ap.add_argument("--limit", type=int, default=0, help="smoke only: first N instances")
    ap.add_argument("--selmode", choices=["setcover", "randomk"], default="setcover",
                    help="Greedy coverage or a matched-size random subset of reachable views. "
                         "The random control requires a completed set-cover run.")
    ap.add_argument("--nullmode", choices=["online", "offline"], default="online",
                    help="Refinement calibration from precomputed normal scores or online rendering.")
    ap.add_argument("--refnull", action="store_true",
                    help="precompute the +/-%.0f deg refine-null table into "
                         "freex_pre_{cls}.json and exit (no episodes; train-side "
                         "assets + pose geometry only)" % REFNULL_DEG)
    a = ap.parse_args()
    budget = Budget(a.max_views, a.max_attempts, a.max_distance_m, a.max_rotation_rad,
                    a.max_joint_rad, a.max_time_s)
    if a.paper_ik and any(getattr(budget, k) is not None for k in COSTS):
        ap.error("Motion budgets require checked paths")
    if a.limit < 0 or a.spp < 1 or a.ndirs < 1 or not 0 < a.cover <= 1:
        ap.error("Invalid sample count, direction count, limit or coverage")
    if Path(a.cls).name != a.cls or not (Path(DATA)/a.cls/"manifest.json").is_file():
        ap.error("Extract the matching category first")
    if not (a.model_root/"models"/a.cls/"detector.pt").is_file():
        ap.error("Inspector weights missing. For other detectors use scripts/evaluate_active.py")
    import sapien_online as SO
    from sapien_online import OnlineCell, gl_c2w_to_sapien_pose

    dev = "cuda"
    global OUTD
    OUTD = a.out / f"spp{a.spp}" / f"dirs{a.ndirs}_cover{a.cover}"
    OUTD.mkdir(parents=True, exist_ok=True)
    debug = OUTD / ("debug_ik" if a.paper_ik else "debug_checked")
    debug.mkdir(exist_ok=True)
    t_start = time.time()

    # ---- class-level one-time precompute cache: pool IK,
    #      set-cover poses, explore-pose null. Poses/null are decided from
    #      train-side assets only -> safe to persist and reuse across restarts.
    BASEPRE = f"{OUTD}/freex_pre_{a.cls}.json"
    PREP = BASEPRE if a.selmode == "setcover" else f"{OUTD}/freex_pre_randk_{a.cls}.json"
    sim = Path(SO.__file__).resolve().parent
    signature = fingerprint(
        dict(category=a.cls, spp=a.spp, ndirs=a.ndirs, cover=a.cover, offsets=DEFL,
             floor=SD_FLOOR, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
             renderer={k: os.getenv(k) for k in ("JITTER", "JITTER_XY", "JITTER_YAW",
                                                   "WRIST_GAIN", "FRAME_SCALE", "DOF_APERTURE")}),
        [__file__, *sorted((ROOT/"roboiad").rglob("*.py")),
         a.model_root/"models"/a.cls, a.model_root/"weights"/"dinov2_vitb14_reg4_pretrain.pth",
         Path(DATA)/a.cls/"transforms_test.json", Path(DATA)/a.cls/"manifest.json",
         *sorted(sim.glob("*.py")), SO.R.PANDA, sim/"textures", sim/"factory_v8_nobelt.glb",
         sim/"objects"/a.cls])
    pre = load_cache(PREP, signature)
    if pre is not None and pre.get("selmode") != a.selmode:
        pre = None
    if pre is not None:
        print(f"[{a.cls}] precompute cache HIT: {PREP}", flush=True)
    # randomk needs the finished set-cover precompute: it defines the matched K
    # (and the IK-reachable pool, reused verbatim so both arms share candidates)
    base = None
    if a.selmode == "randomk" and pre is None:
        if not os.path.exists(BASEPRE):
            sys.exit(f"[{a.cls}] --selmode randomk requires the set-cover "
                     f"precompute {BASEPRE} (defines matched K); run setcover first")
        base = load_cache(BASEPRE, signature)
        if base is None:
            sys.exit("Stale coverage plan. Run setcover again with these inputs")
        if base.get("ndirs") != a.ndirs or base.get("cover_tgt") != a.cover:
            sys.exit(f"[{a.cls}] set-cover precompute config mismatch "
                     f"(ndirs/cover_tgt) -- refusing to match K against it")

    # ---- test list (instance names + labels ONLY; scores/amaps never read)
    manifest = json.loads((Path(DATA)/a.cls/'manifest.json').read_text())
    insts = sorted(['good/'+i for i in manifest['positive_instances']] +
                   [i.rstrip('0123456789')+'/'+i for i in manifest['defect_instances']])
    labels = np.array([int(not i.startswith('good/')) for i in insts])
    N = len(insts)
    if a.limit > 0:
        N = min(N, a.limit)
        print(f"[limit] SMOKE MODE first {N} -- metrics not valid", flush=True)

    # ---- 0. radius from camera geometry
    t0 = time.time()
    rr, tj = estimate_radius(a.cls)
    gax = tj["camera_angle_x"]; gay = tj.get("camera_angle_y") or gax
    W, H = 960, 720
    fx = W / (2 * math.tan(gax / 2)); fy = H / (2 * math.tan(gay / 2))
    K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=torch.float32).to(dev)
    t_radius = time.time() - t0
    print(f"[{a.cls}] dome radius (48-rig mean, camera geometry only) = {rr:.4f} m", flush=True)

    # ---- 1. candidate pool: fib dome + IK feasibility on TRAIN template0
    t0 = time.time()
    cell = OnlineCell(spp=a.spp)
    cell.load_template(a.cls, "template0")
    center0 = cell.center.copy()
    dirs_all = fib_dome(a.ndirs)
    if pre is not None:
        pool = [int(x) for x in pre["pool"]]
        dirs = dirs_all[pool]
        t_pool = float(pre["t_pool"])
        print(f"[{a.cls}] pool (cached): {len(pool)}/{a.ndirs} IK-reachable", flush=True)
    elif base is not None:
        pool = [int(x) for x in base["pool"]]
        dirs = dirs_all[pool]
        t_pool = float(base["t_pool"])
        print(f"[{a.cls}] pool (reused from set-cover precompute): "
              f"{len(pool)}/{a.ndirs} IK-reachable", flush=True)
    else:
        pool = []
        for di, d in enumerate(dirs_all):
            T = lookat_c2w_gl(center0 + rr * d, center0)
            sols = SO.R.ik_camera_solutions(cell.robot, cell.links, cell.pin,
                                            gl_c2w_to_sapien_pose(T))
            if sols: pool.append(di)
        dirs = dirs_all[pool]
        t_pool = time.time() - t0
        print(f"[{a.cls}] pool: {len(pool)}/{a.ndirs} IK-reachable ({t_pool:.1f}s)", flush=True)

    # ---- 2. set-cover on the pool (train template GS anchors, z-buffer visibility)
    t0 = time.time()
    import torch.nn.functional as Fnn
    from gsplat import rasterization
    inspector = Inspector(a.cls, root=a.model_root, device=dev)
    inspector._load_templates()
    p_tmpls = inspector.templates
    tmpl_ids = list(range(4))
    p0 = p_tmpls[0]
    Xall = p0["means"].detach()
    ridx = np.random.RandomState(0).choice(len(Xall), min(4000, len(Xall)), replace=False)
    X = Xall[ridx].cpu().numpy()

    def render_depth(w2ct):
        rc, _, _ = rasterization(
            p0["means"], Fnn.normalize(p0["quats"], dim=-1), torch.exp(p0["scales"]),
            torch.sigmoid(p0["opacities"]), p0["colors"], w2ct[None], K[None], W, H,
            render_mode="RGB+ED", packed=False,
            sh_degree=int(round(p0["colors"].shape[1] ** 0.5)) - 1
            if p0["colors"].dim() >= 3 and p0["colors"].shape[1] > 1 else 0)
        return rc[0, ..., 3].detach().cpu().numpy()

    NVp, NA = len(dirs), len(X)
    q = np.zeros((NVp, NA), np.float32)
    for j, d in enumerate(dirs) if pre is None else []:
        T_gl = lookat_c2w_gl(center0 + rr * d, center0)
        c2w = T_gl @ GLGL; w2c = np.linalg.inv(c2w)
        w2ct = torch.tensor(w2c, dtype=torch.float32).to(dev)
        rrps = [Image.fromarray((render_w2c(pt, w2ct, K, W, H, dev).cpu().numpy() * 255)
                                .astype(np.uint8)) for pt in p_tmpls]
        bbs = []
        for r in rrps:
            m = mask_of(r); ys, xs = np.where(m)
            if len(xs) >= 200: bbs.append((xs.min(), ys.min(), xs.max(), ys.max()))
        if not bbs: continue
        x0 = min(b[0] for b in bbs); y0 = min(b[1] for b in bbs)
        x1 = max(b[2] for b in bbs); y1 = max(b[3] for b in bbs)
        L = max(x1 - x0, y1 - y0) / 0.66; cx = (x0 + x1) / 2.; cy = (y0 + y1) / 2.
        Xc = (w2c[:3, :3] @ X.T).T + w2c[:3, 3]; zc = Xc[:, 2]
        u = fx * Xc[:, 0] / np.clip(zc, 1e-6, None) + W / 2
        v = fy * Xc[:, 1] / np.clip(zc, 1e-6, None) + H / 2
        u392 = ((u - (cx - L / 2)) / L * 448 - 28); v392 = ((v - (cy - L / 2)) / L * 448 - 28)
        inb = (zc > 0) & (u392 >= 0) & (u392 < 392) & (v392 >= 0) & (v392 < 392)
        dm = render_depth(w2ct)
        ui = np.clip(u, 0, W - 1).astype(int); vi_ = np.clip(v, 0, H - 1).astype(int)
        zbuf = dm[vi_, ui]
        q[j] = np.where(inb & (zbuf > 0) & (zc <= zbuf * 1.03 + 0.01), 1.0, 0.0)
    D = angdist(dirs)
    if pre is not None:
        sel = [int(x) for x in pre["sel"]]
        cov = float(pre["cov"]); ncov = int(pre["n_coverable"])
        tour = [int(x) for x in pre["tour"]]
        motion_explore = float(pre["motion_explore"])
        t_geom = float(pre["t_geom"])
        Kx = len(sel)
        print(f"[{a.cls}] set-cover (cached): K={Kx} cov={cov:.4f}/{a.cover} of "
              f"{ncov} coverable; tour motion {motion_explore:.2f} rad", flush=True)
    else:
        if a.selmode == "randomk":
            # ablation control: SAME K, SAME pool, poses drawn uniformly at
            # random (fixed seed, per-class deterministic; pure geometry, no
            # test data touched). Coverage of the random pick is measured with
            # the SAME q matrix / coverable definition as greedy_cover.
            Kmatch = len(base["sel"])
            rs = np.random.RandomState(0)
            sel = sorted(int(x) for x in rs.choice(len(dirs), Kmatch, replace=False))
            coverable = q.sum(0) >= 1; ncov = int(coverable.sum())
            cov = float((q[sel].sum(0) > 0)[coverable].mean()) if ncov else float("nan")
        else:
            picked, cov, ncov = greedy_cover(q, a.cover)
            sel = sorted(picked)
        front = np.array([np.cos(np.radians(32)) * np.cos(np.radians(-90)),
                          np.cos(np.radians(32)) * np.sin(np.radians(-90)),
                          np.sin(np.radians(32))])
        start = max(sel, key=lambda j: float(dirs[j] @ front))
        tour, motion_explore = nn_tour(D, sel, start)
        t_geom = time.time() - t0
        Kx = len(sel)
        print(f"[{a.cls}] {a.selmode}: K={Kx} cov={cov:.4f}/{a.cover} of {ncov} coverable "
              f"({t_geom:.1f}s); tour motion {motion_explore:.2f} rad", flush=True)

    if not Kx:
        raise RuntimeError("No reachable coverage views")
    plan = {"offsets": DEFL, "category": a.cls, "signature": signature, "center": center0.tolist(),
            "poses": [lookat_c2w_gl(center0 + rr * dirs[j], center0).tolist() for j in tour]}
    (OUTD / f"plan_{a.selmode}_{a.cls}.json").write_text(json.dumps(plan, allow_nan=False))
    # ---- detector + scoring chain
    cond = inspector.model
    gauss = get_gaussian_kernel(5, 4).to(dev)

    def topk(am, r=0.01):
        f = torch.tensor(am).flatten()
        return float(f.topk(max(1, int(f.numel() * r))).values.mean())

    def render_refs(c2w):
        w2c = torch.tensor(np.linalg.inv(c2w @ GLGL), dtype=torch.float32).to(dev)
        return [Image.fromarray((render_w2c(pt, w2c, K, W, H, dev).cpu().numpy() * 255)
                                .astype(np.uint8)) for pt in p_tmpls]

    def score_img(seg_pil, refs):
        segc, refcs, box = fixbox_union(seg_pil, refs)
        with torch.no_grad():
            amc_t = [gauss(cal_anomaly_maps(*cond(RD._tf(segc)[None].to(dev),
                                                  ref_img=RD._tf(rc)[None].to(dev),
                                                  corrupt=None)[:2], CROP)[0])[0, 0].cpu().numpy()
                     for rc in refcs]
        amc = np.minimum.reduce(amc_t)
        return topk(amc), amc, box

    def score_view(seg_pil, c2w):
        rrps = render_refs(c2w)
        s, amc, box = score_img(seg_pil, rrps)
        return s, amc, box, rrps

    def shoot(T, limits=None):
        """render+mask+white composite; returns (comp_img, wall) or (None, wall)."""
        t0 = time.time()
        rgb, ok = cell.render_at(T, limits=limits)
        if not ok: return None, time.time() - t0
        omask = cell.object_mask()
        comp = rgb.copy(); comp[omask == 0] = 255
        return comp, time.time() - t0

    # ---- 3. class-level explore-pose null (train-side one-time precompute:
    #         poses are fixed per class)
    if pre is not None:
        null_mu = np.array([np.nan if x is None else float(x) for x in pre["null_mu"]])
        null_sd = np.array([np.nan if x is None else float(x) for x in pre["null_sd"]])
        t_classnull = float(pre["t_classnull"])
        per_null_sample = float(pre["per_null_sample"])
        n_null_render = int(pre["n_null_render"])
        print(f"[{a.cls}] class-null (cached): {n_null_render} samples over {Kx} poses; "
              f"undefined poses: {int(np.isnan(null_mu).sum())}", flush=True)
    else:
        t0 = time.time()
        nullsamp = [[] for _ in sel]                 # per selected pose: template scores
        n_null_render = 0
        for t in tmpl_ids:
            cell.load_template(a.cls, f"template{t}")
            ctr_t = cell.center.copy()
            for kk, j in enumerate(sel):
                T = lookat_c2w_gl(ctr_t + rr * dirs[j], ctr_t)
                comp, _ = shoot(T)
                if comp is None: continue
                rrps = render_refs(T)
                refs3 = [rrps[ii] for ii, tid in enumerate(tmpl_ids) if tid != t]
                if not refs3: continue
                sT, _, _ = score_img(Image.fromarray(comp), refs3)
                nullsamp[kk].append(sT); n_null_render += 1
        null_mu = np.full(Kx, np.nan); null_sd = np.full(Kx, np.nan)
        for kk in range(Kx):
            if len(nullsamp[kk]) >= 2:
                null_mu[kk] = float(np.mean(nullsamp[kk]))
                null_sd[kk] = float(max(np.std(nullsamp[kk]), SD_FLOOR))
        t_classnull = time.time() - t0
        per_null_sample = t_classnull / max(n_null_render, 1)
        print(f"[{a.cls}] class-null: {n_null_render} samples over {Kx} poses "
              f"({t_classnull:.1f}s, {per_null_sample:.2f}s/sample); "
              f"undefined poses: {int(np.isnan(null_mu).sum())}", flush=True)
        json.dump({"signature": signature, "ndirs": a.ndirs, "cover_tgt": a.cover, "radius": round(rr, 4),
                   "selmode": a.selmode,
                   "cov_setcover_ref": (float(base["cov"]) if base is not None else None),
                   "pool": [int(x) for x in pool],
                   "sel": [int(x) for x in sel], "tour": [int(x) for x in tour],
                   "motion_explore": float(motion_explore),
                   "cov": float(cov), "n_coverable": int(ncov),
                   "null_mu": [None if np.isnan(x) else float(x) for x in null_mu],
                   "null_sd": [None if np.isnan(x) else float(x) for x in null_sd],
                   "t_pool": round(t_pool, 1), "t_geom": round(t_geom, 1),
                   "t_classnull": round(t_classnull, 1),
                   "per_null_sample": round(per_null_sample, 3),
                   "n_null_render": int(n_null_render)},
                  open(PREP, "w"), indent=1, allow_nan=False)
        print(f"[{a.cls}] precompute cached -> {PREP}", flush=True)

    if a.prepare_only:
        return

    # ---- 3b. refine-null offline table: once the K explore poses are
    #          fixed, their +/-REFNULL_DEG deflections (the episode's first-rung
    #          refine poses, SAME refine_pose construction) are fixed too ->
    #          their null is precomputable train-side exactly like the explore
    #          class-null (template-anchored, exclude-self GS refs). Sides that
    #          the arm cannot reach on the templates stay None (episode falls
    #          back to the online null for those views).
    refine_null_tab = (pre or {}).get("refine_null")
    t_refnull_once = float((pre or {}).get("t_refnull_once") or 0.0)
    if a.refnull:
        if refine_null_tab is not None:
            print(f"[{a.cls}] refine_null already in {PREP}; nothing to do", flush=True)
            return
        t0 = time.time()
        rsamp = {}; n_rn = 0; n_rn_ikfail = 0
        for t in tmpl_ids:
            cell.load_template(a.cls, f"template{t}")
            ctr_t = cell.center.copy()
            for kk, j in enumerate(sel):
                campos = ctr_t + rr * dirs[j]
                for sg in (+1., -1.):
                    T = refine_pose(campos, ctr_t, sg * REFNULL_DEG, pull=0.0)
                    comp, _ = shoot(T)
                    if comp is None:
                        n_rn_ikfail += 1; continue
                    rrps = render_refs(T)
                    refs3 = [rrps[ii] for ii, tid in enumerate(tmpl_ids) if tid != t]
                    if not refs3: continue
                    sT, _, _ = score_img(Image.fromarray(comp), refs3)
                    rsamp.setdefault((kk, sg), []).append(sT); n_rn += 1
        refine_null_tab = {}
        for kk in range(Kx):
            ent = {}
            for name, sg in (("plus", 1.0), ("minus", -1.0)):
                ss = rsamp.get((kk, sg), [])
                ent[name] = [float(np.mean(ss)), float(max(np.std(ss), SD_FLOOR))] \
                    if len(ss) >= 2 else None
            refine_null_tab[str(kk)] = ent
        t_refnull_once = time.time() - t0
        prej = json.load(open(PREP))
        prej["refine_null"] = refine_null_tab
        prej["refnull_deg"] = float(REFNULL_DEG)
        prej["t_refnull_once"] = round(t_refnull_once, 1)
        prej["n_refnull_render"] = int(n_rn)
        prej["n_refnull_ikfail"] = int(n_rn_ikfail)
        json.dump(prej, open(PREP, "w"), indent=1, allow_nan=False)
        nnul = sum(1 for e in refine_null_tab.values()
                   for s_ in ("plus", "minus") if e[s_] is None)
        print(f"[{a.cls}] refine-null table: {n_rn} samples over {Kx} poses x 2 sides "
              f"({t_refnull_once:.1f}s, ik_fail={n_rn_ikfail}, None sides={nnul}) "
              f"-> {PREP}", flush=True)
        return
    if a.nullmode == "offline":
        print(f"[{a.cls}] nullmode=offline: refine_null table "
              f"{'FOUND' if refine_null_tab else 'MISSING -> full online fallback'}",
              flush=True)

    # ---- 4. per-instance online episode
    res = []; pending = []
    localization = Localization("shared_box_56")
    def exhausted():
        return (not left.views or not left.attempts or
                (left.time_s is not None and left.time_s < T_CAPTURE + T_INFER))

    def acquire(T, stage):
        nonlocal left
        t0 = time.perf_counter()
        limits = None if a.paper_ik else SO.motion.MotionLimits(
            joint_step_rad=a.joint_step_rad, **{k: getattr(left, k) for k in COSTS})
        comp, wall = shoot(T, limits)
        info = dict(cell.last_motion, requested=T.tolist(), stage=stage)
        left = replace(left, attempts=left.attempts-1)
        if comp is not None:
            left = consume(left, info.get("cost", dict.fromkeys(COSTS, 0.0)))
            info.update(executed=cell.last_pose.tolist(), pose_error=list(cell.last_pose_err))
        info["acquisition_s"] = time.perf_counter() - t0
        rec["attempts"].append(info)
        return comp, wall

    for i in range(N):
        typ, inst = insts[i].split("/")
        if typ == "good": cell.load_normal(a.cls, inst)
        else:             cell.load_instance(a.cls, typ, inst)
        left = budget
        if not a.paper_ik:
            cell.reset_arm()
        ctr = cell.center.copy()
        rec = {"inst": insts[i], "label": int(labels[i]), "views": [],
               "ik_fail_explore": 0, "attempts": []}
        t_views = 0.0
        # explore: tour over the K selected free poses
        for j in tour:
            if exhausted(): break
            kk = sel.index(j)
            T = lookat_c2w_gl(ctr + rr * dirs[j], ctr)
            comp, t_r = acquire(T, "coverage")
            t_views += t_r
            if comp is None:
                rec["ik_fail_explore"] += int(cell.last_motion["status"] == "ik_failure")
                continue
            t0 = time.time()
            s, amc, box, rrps = score_view(Image.fromarray(comp), T)
            rec["attempts"][-1]["inference_s"] = time.time() - t0
            t_views += time.time() - t0
            v = {"pose": kk, "s_raw": round(s, 4)}
            if not np.isnan(null_mu[kk]):
                v["z"] = round((s - null_mu[kk]) / null_sd[kk], 3)
            v["attempt"] = len(rec["attempts"]) - 1
            rec["views"].append(v)
            if labels[i]:
                localization.add(i, v, paper_pair(amc, cell.last_mask, box))
            if i < 1:
                tag = "_randk" if a.selmode == "randomk" else ""
                Image.fromarray(comp).save(f"{debug}/free{tag}_{a.cls}_{typ}_{inst}_p{kk}.png")
        rec["t_explore_wall"] = round(t_views, 2)
        # refine around best-z explore pose
        zs = [v["z"] for v in rec["views"] if "z" in v]
        t_ref = 0.0; motion_ref = 0.0
        if zs:
            vb = max((v for v in rec["views"] if "z" in v), key=lambda v: v["z"])
            jb = sel[vb["pose"]]
            rec["best_pose"] = vb["pose"]; rec["best_z"] = vb["z"]
            campos = ctr + rr * dirs[jb]
            motion_ref = float(D[tour[-1], jb]) / ANG_SPEED \
                + np.deg2rad(12.) / ANG_SPEED + np.deg2rad(24.) / ANG_SPEED
            used = set()
            for sgn, ladder in SLOTS:
                if exhausted(): break
                got = False
                for mag in ladder:
                    if exhausted(): break
                    if round(sgn * mag, 1) in used: continue
                    T = refine_pose(campos, ctr, sgn * mag, pull=0.0)
                    comp, t_r = acquire(T, "refinement")
                    t_ref += t_r
                    if comp is None: continue
                    used.add(round(sgn * mag, 1))
                    t0 = time.time()
                    s, amc, box, rrps = score_view(Image.fromarray(comp), T)
                    rec["attempts"][-1]["inference_s"] = time.time() - t0
                    t_ref += time.time() - t0
                    v = {"defl": sgn * mag, "s_raw": round(s, 4), "refine": True}
                    pending.append({"v": v, "T": T, "s_raw": s, "rrps": rrps,
                                    "kk": vb["pose"], "defl": sgn * mag})
                    v["attempt"] = len(rec["attempts"]) - 1
                    if labels[i]:
                        localization.add(i, v, paper_pair(amc, cell.last_mask, box))
                    rec["views"].append(v); got = True
                    break
                if not got:
                    rec.setdefault("ik_fail_sides", []).append(int(sgn * ladder[0]))
        rec["remaining"] = asdict(left)
        rec["stop"] = "view_limit" if not left.views else "attempt_limit" if not left.attempts else "time_limit" if exhausted() else "plan_end"
        rec["checked_cost"] = None if a.paper_ik else {
            k: sum(x["cost"][k] for x in rec["attempts"] if x["status"] == "ok") for k in COSTS}
        rec["t_refine_wall"] = round(t_ref, 2)
        if not a.paper_ik:
            # The historical shortcut assumes two successful nominal offsets.
            def travel(stage):
                return sum(x["cost"]["time_s"] - T_CAPTURE - T_INFER
                           for x in rec["attempts"] if x["stage"] == stage and x["status"] == "ok")
            motion_ref = travel("refinement")
            rec["motion_explore_s"] = travel("coverage")
        else:
            rec["motion_explore_s"] = motion_explore / ANG_SPEED
        rec["motion_refine_s"] = motion_ref
        res.append(rec)
        print(f"[{i+1}/{N}] {insts[i]:24s} explore_z_max={max(zs) if zs else float('nan'):.2f} "
              f"nview={len(rec['views'])} t_exp={rec['t_explore_wall']}s "
              f"t_ref={rec['t_refine_wall']}s", flush=True)

    # ---- 5. refine null: nullmode=offline -> class-level refine_null table
    #         lookup (the view must have the nominal refinement offset and
    #         have a table entry, else use online fallback); online (or no
    #         table) -> render calibration views in batches per template.
    n_null_offline = 0
    if a.nullmode == "offline" and refine_null_tab:
        pend_online = []
        for pv in pending:
            ent = None
            if abs(abs(pv["defl"]) - REFNULL_DEG) < 1e-6:
                ent = (refine_null_tab.get(str(pv["kk"])) or {}).get(
                    "plus" if pv["defl"] > 0 else "minus")
            if ent:
                mu, sd = float(ent[0]), float(ent[1])
                v = pv["v"]
                v["z"] = round((pv["s_raw"] - mu) / sd, 3)
                v["null_src"] = "offline"; n_null_offline += 1
            else:
                pend_online.append(pv)
    else:
        pend_online = pending
    t0 = time.time(); n_null_ikfail = 0; n_ref_null = 0
    nullscores = [[] for _ in pend_online]
    for t in (tmpl_ids if pend_online else []):
        cell.load_template(a.cls, f"template{t}")
        for kkk, pv in enumerate(pend_online):
            comp, _ = shoot(pv["T"])
            if comp is None:
                n_null_ikfail += 1; continue
            refs3 = [pv["rrps"][ii] for ii, tid in enumerate(tmpl_ids) if tid != t]
            if not refs3: continue
            sT, _, _ = score_img(Image.fromarray(comp), refs3)
            nullscores[kkk].append(sT); n_ref_null += 1
    for kkk, pv in enumerate(pend_online):
        ns = nullscores[kkk]; v = pv["v"]
        v["n_null"] = len(ns)
        if len(ns) >= 2:
            mu = float(np.mean(ns)); sd = float(max(np.std(ns), SD_FLOOR))
            v["z"] = round((pv["s_raw"] - mu) / sd, 3)
    t_nullpass = time.time() - t0
    print(f"[{a.cls}] refine null: {n_null_offline} offline lookups + "
          f"{len(pend_online)} online views; online pass {t_nullpass:.1f}s "
          f"({n_ref_null} samples, ik_fail={n_null_ikfail})", flush=True)

    # ---- 6. fuse + metrics
    y = np.array([r["label"] for r in res])
    fused_z, naive_z, fused_raw, nviews = [], [], [], []
    for r in res:
        verified, naive = active_readout(r["views"], r.get("best_pose"))
        raw = [v["s_raw"] for v in r["views"]]
        fused_z.append(np.nan if verified is None else verified)
        naive_z.append(np.nan if naive is None else naive)
        fused_raw.append(max(raw) if raw else np.nan)
        nviews.append(len(r["views"]))
        r["top1"] = max(range(len(raw)), key=lambda j: r["views"][j].get("z", -math.inf), default=None)
        r["fused_z"] = verified
        r["naive_max_z"] = naive
    fused_z, naive_z, fused_raw = (np.asarray(scores) for scores in (fused_z, naive_z, fused_raw))

    def safe_auc(ss):
        auc = object_metrics(y, ss)["object_auroc"]
        return None if auc is None else round(auc, 4)

    auc_z = safe_auc(fused_z)
    auc_raw = safe_auc(fused_raw)
    # explore-only ablation (no refine)
    fz_exp = []
    for r in res:
        zs = [v["z"] for v in r["views"] if "z" in v and not v.get("refine")]
        fz_exp.append(max(zs) if zs else np.nan)
    fz_exp = np.array(fz_exp)
    auc_z_explore = safe_auc(fz_exp)

    # ---- timing accounts (per instance)
    t_null_pi = t_nullpass / N
    t_meas = [r["motion_explore_s"] + r["t_explore_wall"] + r["motion_refine_s"]
              + r["t_refine_wall"] + t_null_pi for r in res]
    t_model = [modeled_inspection_time(
        len(r["views"]), (r["motion_explore_s"] + r["motion_refine_s"]) * ANG_SPEED, t_null_pi)
        for r in res]
    t_checked_ep = [r["checked_cost"]["time_s"] for r in res] if not a.paper_ik else None
    # counterfactual: explore null shot per instance instead of per class
    t_cf_extra = len(tmpl_ids) * Kx * per_null_sample

    out = {"signature": signature, "path_protocol": "historical_ik" if a.paper_ik else "checked",
           "budget": asdict(budget), "joint_step_rad": a.joint_step_rad,
           "n_empty": sum(not r["views"] for r in res), **object_metrics(y, fused_z),
           "cls": a.cls, "n": N, "radius": round(rr, 4), "ndirs": a.ndirs,
           "selmode": a.selmode,
           "n_pool": len(pool), "k_explore": Kx, "cover_tgt": a.cover,
           "cov": round(cov, 4), "n_coverable": ncov,
           "sel_azel": [[round(float(np.degrees(np.arctan2(dirs[j][1], dirs[j][0]))), 1),
                         round(float(np.degrees(np.arcsin(dirs[j][2]))), 1)] for j in sel],
           "auc_fused_z": auc_z, "auc_naive_max_z": safe_auc(naive_z),
           "auc_fused_raw": auc_raw,
           "auc_explore_only_z": auc_z_explore,
           "mean_views": round(float(np.mean(nviews)), 1),
           "mean_ik_fail_explore": round(float(np.mean([r["ik_fail_explore"] for r in res])), 2),
           "n_ik_fail_sides": int(sum(len(r.get("ik_fail_sides", [])) for r in res)),
           "t_measured_pi": round(float(np.mean(t_meas)), 1),
           "t_paper_model_pi": round(float(np.mean(t_model)), 1) if a.paper_ik else None,
           "t_checked_model_pi": None if a.paper_ik else round(float(np.mean(t_checked_ep)), 3),
           "t_checked_plus_null_pi": None if a.paper_ik else round(float(np.mean(t_model)), 3),
           "motion_limits": None if a.paper_ik else asdict(SO.motion.MotionLimits(joint_step_rad=a.joint_step_rad)),
           "timing_model": {"capture_s_per_view": T_CAPTURE, "inference_s_per_view": T_INFER,
                            "angular_speed_rad_s": ANG_SPEED},
           "t_breakdown_pi": {
               "motion_explore": round(float(np.mean([r["motion_explore_s"] for r in res])), 2),
               "explore_wall": round(float(np.mean([r["t_explore_wall"] for r in res])), 1),
               "motion_refine": round(float(np.mean([r["motion_refine_s"] for r in res])), 2),
               "refine_wall": round(float(np.mean([r["t_refine_wall"] for r in res])), 1),
               "refine_null_amortized": round(t_null_pi, 2)},
           "train_side_once": {"t_pool": round(t_pool, 1), "t_geom": round(t_geom, 1),
                               "t_classnull": round(t_classnull, 1),
                               "per_null_sample_s": round(per_null_sample, 2),
                               "t_refnull_once": round(t_refnull_once, 1)},
           "counterfactual_per_instance_explore_null_s": round(t_cf_extra, 1),
           "n_null_ikfail_refine": n_null_ikfail,
           "nullmode": a.nullmode,
           "n_refine_null_offline": int(n_null_offline),
           "n_refine_null_online_views": len(pend_online),
           "precompute_cached": pre is not None,
           "runtime_s": round(time.time() - t_start, 1),
           "per_instance": res}
    suffix = ("_randk" if a.selmode == "randomk" else "") + ("_nulloffline" if a.nullmode == "offline" else "")
    suffix += "" if a.paper_ik else "_checked"
    if budget != Budget(64, 128) or a.joint_step_rad != 0.04:
        suffix += "_budget" + fingerprint(dict(**asdict(budget), step=a.joint_step_rad), [])[:10]
    outp = OUTD / (f"free_explore_{a.cls}" + suffix + (f"_smoke{a.limit}" if a.limit else "") + ".json")
    out.update(localization.finish(archive=outp.with_suffix(".npz")))
    outp.write_text(json.dumps(out, indent=1, allow_nan=False))
    print(json.dumps({k: v for k, v in out.items() if k != "per_instance"}, indent=1, allow_nan=False))
    print(f"saved {outp}", flush=True)


if __name__ == "__main__":
    main()
