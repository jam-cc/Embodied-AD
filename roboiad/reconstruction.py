"""3DGS optimizer adapted for explicit camera intrinsics and portable manifests."""
import os, math, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from types import SimpleNamespace
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
G = SimpleNamespace(DATA=None)

def load_views(*args):
    raise RuntimeError("Call scripts/build_reference.py with a calibrated dataset manifest")

def load_ply_points(path):
    """minimal PLY (ascii or binary) -> (xyz [N,3], rgb [N,3] in 0..1). Uses plyfile if available."""
    from plyfile import PlyData
    ply = PlyData.read(path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    if "red" in v.dtype.names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float32) / 255.0
    else:
        rgb = np.full_like(xyz, 0.5)
    return xyz, rgb

def knn_scale(xyz, k=4, chunk=8192, ref_max=16000):
    """mean dist to k-NN, computed against a random subsample (fast, fine for init scales).
    Avoids the O(N^2) NxN cdist that hangs at 161k points."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor(xyz, device=dev)
    N = x.shape[0]
    ref = x if N <= ref_max else x[torch.randperm(N, device=dev)[:ref_max]]
    out = torch.empty(N, device=dev)
    for i in range(0, N, chunk):
        d = torch.cdist(x[i:i + chunk], ref)        # [chunk, ref]
        out[i:i + chunk] = d.topk(min(k + 1, ref.shape[0]), largest=False).values[:, 1:].mean(1)
    return out.clamp(1e-4, 0.1).cpu()

def _ssim(x, y, C1=0.01**2, C2=0.03**2):
    mu_x = F.avg_pool2d(x, 3, 1, 1); mu_y = F.avg_pool2d(y, 3, 1, 1)
    sx = F.avg_pool2d(x * x, 3, 1, 1) - mu_x**2
    sy = F.avg_pool2d(y * y, 3, 1, 1) - mu_y**2
    sxy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    s = ((2*mu_x*mu_y+C1)*(2*sxy+C2))/((mu_x**2+mu_y**2+C1)*(sx+sy+C2))
    return s.mean()

def build(cls, template, iters=15000, device="cuda", init_ply=None, mask_root=None,
          data_root=None, out_root=None, white_bg=False,
          mcmc=False, cap_max=120000, sh_degree=0, sh_reg=0.0):
    if out_root is None:
        raise ValueError("An output root is required")
    if data_root:
        G.DATA = data_root
    if init_ply is None:
        raise ValueError("An explicit initialization point cloud is required. "
                         "Use scripts/build_reference.py for the hull-only RoboIAD-40 builder.")
    xyz, rgb = load_ply_points(init_ply)
    N = len(xyz)
    print(f"[{cls}/{template}] 3DGS init {N} points from {init_ply}", flush=True)
    means = torch.tensor(xyz, device=device)
    sc = knn_scale(xyz).to(device)
    scales = torch.log(sc[:, None].repeat(1, 3))
    quats = torch.zeros(N, 4, device=device); quats[:, 0] = 1
    opac = torch.logit(torch.full((N,), 0.1, device=device))
    C0 = 0.28209479177387814
    sh0 = ((torch.tensor(rgb, device=device).clamp(1e-4, 1 - 1e-4) - 0.5) / C0)[:, None, :]
    n_sh = (sh_degree + 1) ** 2
    if n_sh > 1:  # SH degree>0: [N,1,3] dc + zeros rest -> [N, n_sh, 3] (view-dependent)
        sh0 = torch.cat([sh0, torch.zeros(N, n_sh - 1, 3, device=device)], dim=1)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means), "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats), "opacities": torch.nn.Parameter(opac),
        "colors": torch.nn.Parameter(sh0)}).to(device)
    lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": v, "name": k}], eps=1e-15) for k, v in lrs.items()}
    scene_scale = float(np.linalg.norm(xyz - xyz.mean(0), axis=1).mean())
    if mcmc:   # 3DGS-MCMC (NeurIPS24): fixed budget + relocate low-opacity gaussians -> kills floaters
        strat = MCMCStrategy(verbose=False, cap_max=cap_max, min_opacity=0.01,
                             refine_start_iter=500, refine_stop_iter=int(iters * 0.75), refine_every=100)
        print(f"[{cls}/{template}] MCMC strategy cap_max={cap_max}", flush=True)
        state = strat.initialize_state()
    else:
        strat = DefaultStrategy(verbose=False, key_for_gradient="means2d",
                                refine_start_iter=500, refine_stop_iter=int(iters * 0.6),
                                reset_every=3000, refine_every=100, grow_scale3d=0.01)
        state = strat.initialize_state(scene_scale=scene_scale)
    strat.check_sanity(params, opts)
    bg = torch.ones(3, device=device)

    views = load_views(cls, template, "train")
    imgs, w2cs, Ks, masks = [], [], [], []
    for vw in views:
        im = torch.tensor(np.array(Image.open(vw["path"]).convert("RGB")), device=device).float() / 255.
        H, W = im.shape[:2]
        imgs.append(im); w2cs.append(vw["w2c"].to(device)); Ks.append(torch.tensor(vw["K"], dtype=torch.float32).to(device))
        m = None
        if mask_root:
            vidx = int(os.path.splitext(os.path.basename(vw["path"]))[0].lstrip("v"))
            bp = os.path.join(mask_root, cls, template, f"v{vidx:03d}.png")
            if os.path.exists(bp):
                m = torch.tensor((np.array(Image.open(bp).convert("L")) > 127).astype(np.float32), device=device)
        masks.append(m)
    H, W = imgs[0].shape[:2]

    def render(w2c, K, w, h, active_sh=sh_degree):
        rc, alpha, meta = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), params["colors"], w2c[None], K[None], w, h,
            render_mode="RGB+ED", packed=False, sh_degree=active_sh, backgrounds=(bg[None] if white_bg else None))
        return rc, alpha, meta

    t0 = time.time()
    for it in range(iters):
        i = it % len(imgs)
        H, W = imgs[i].shape[:2]
        active_sh = min(sh_degree, it // max(1, iters // 4))  # ramp SH degree 0->sh_degree
        rc, alpha, meta = render(w2cs[i], Ks[i], W, H, active_sh=active_sh)
        pred = rc[0, ..., :3]
        gt = imgs[i]
        if white_bg and masks[i] is not None:
            m = masks[i][..., None]; gt = gt * m + (1.0 - m)
        l1 = (pred - gt).abs().mean()
        ssim = 1 - _ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * ssim
        if n_sh > 1 and sh_reg > 0:   # ADAPTIVE SH: L1 on higher-order coeffs -> effective degree self-adapts
            loss = loss + sh_reg * params["colors"][:, 1:, :].abs().mean()  # matte->~0 (no rainbow), glossy->data overrides
        if mcmc:   # MCMC sparsity regularizers (encourage minimal opacity/scale -> relocatable floaters)
            loss = loss + 0.01 * torch.sigmoid(params["opacities"]).abs().mean() \
                        + 0.01 * torch.exp(params["scales"]).abs().mean()
        strat.step_pre_backward(params, opts, state, it, meta)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        with torch.no_grad():
            params["scales"].data.clamp_(min=math.log(1e-4), max=math.log(0.3 * scene_scale + 1e-6))
        if mcmc:
            strat.step_post_backward(params, opts, state, it, meta, lr=lrs["means"])
        else:
            strat.step_post_backward(params, opts, state, it, meta, packed=False)
        if it % 2000 == 0:
            print(f"  it{it} loss{loss.item():.4f} ng{params['means'].shape[0]} {time.time()-t0:.0f}s", flush=True)
    print(f"[{cls}/{template}] 3DGS trained {params['means'].shape[0]} gaussians in {time.time()-t0:.0f}s", flush=True)

    outdir = os.path.join(out_root, cls, template); os.makedirs(outdir, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in params.items()}, os.path.join(outdir, "gs.pt"))
    # val: render 4 train views
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    vs = load_views(cls, template, "train")[::12][:4]
    fig, ax = plt.subplots(3, 4, figsize=(16, 12))
    for j, vw in enumerate(vs):
        im = Image.open(vw["path"]).convert("RGB"); W, H = im.size
        K = torch.tensor(vw["K"], dtype=torch.float32).cuda()
        rc, alpha, _ = render(vw["w2c"].cuda(), K, W, H)
        pr = rc[0, ..., :3].clamp(0, 1).detach().cpu().numpy()
        d = rc[0, ..., 3].detach().cpu().numpy()          # expected depth (shape/geometry)
        dm = d > 0
        dn = np.zeros_like(d)
        if dm.sum() > 0:
            lo, hi = np.percentile(d[dm], 2), np.percentile(d[dm], 98)
            dn = np.clip((d - lo) / (hi - lo + 1e-9), 0, 1)
        ax[0, j].imshow(np.array(im)); ax[0, j].set_title(f"real v{j}"); ax[0, j].axis("off")
        ax[1, j].imshow(pr); ax[1, j].set_title("3DGS RGB"); ax[1, j].axis("off")
        ax[2, j].imshow(dn, cmap="turbo"); ax[2, j].set_title("3DGS depth (shape)"); ax[2, j].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "val3dgs.png"), dpi=85)
    print(f"[{cls}/{template}] val -> {outdir}/val3dgs.png", flush=True)
    return params, render
