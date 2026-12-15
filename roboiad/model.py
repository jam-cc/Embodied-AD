"""Conditioned detector extracted from the validated implementation.
The architecture and tensor operations are preserved; backbone loading is offline.
"""
import math, random, os, sys
from pathlib import Path
os.environ.setdefault("XFORMERS_DISABLED", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import numpy as np
import torch
import torch.nn as nn
from functools import partial
from torchvision import transforms
from dinov2.models.vision_transformer import vit_base
from .decoder.vision_transformer import Attention, Mlp, LinearAttention2
from .metrics import get_gaussian_kernel

IMAGE_SIZE, CROP = 448, 392
TARGET = [2, 3, 4, 5, 6, 7, 8, 9]
FUSE_E = [[0, 1, 2, 3], [4, 5, 6, 7]]
FUSE_B = list(range(8))
_tf = transforms.Compose([transforms.Resize(IMAGE_SIZE), transforms.CenterCrop(CROP),
    transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def load_encoder(weights):
    encoder = vit_base(patch_size=14, img_size=518, block_chunks=0, init_values=1e-8,
                       num_register_tokens=4, interpolate_antialias=False, interpolate_offset=.1)
    encoder.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    return encoder

class CrossAttention(nn.Module):
    """decoder tokens (query) attend to reference tokens (key/value)."""
    def __init__(self, dim, num_heads=12, qkv_bias=True):
        super().__init__()
        self.nh = num_heads; self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, ref):
        B, N, C = x.shape; M = ref.shape[1]
        q = self.q(x).reshape(B, N, self.nh, C // self.nh).permute(0, 2, 1, 3)
        kv = self.kv(ref).reshape(B, M, 2, self.nh, C // self.nh).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)

class CondDecoderBlock(nn.Module):
    """Dinomaly decoder block (self-attn + MLP) + a reference-conditioning sublayer.

    cond_mode="global": decoder tokens attend to ALL reference tokens (spatially UNAWARE). Diagnosed
      inert/non-load-bearing on MAD: a wrong-pose reference does as well as the correct one, because
      global attention pools reference *content* and discards *position* — but Missing detection is a
      position-aligned occupancy question ("is there material at THIS pixel?").
    cond_mode="align": POSITION-ALIGNED fusion. The P reference patch tokens align 1:1 with the decoder's
      last P (patch) tokens (same DINO grid, same raster order). Token k conditions ONLY on reference
      token k via a per-position MLP over concat[x_k, ref_k]. Uses position -> Missing occupancy works;
      wrong pose -> misaligned reference -> residual garbage -> COLLAPSES (genuinely load-bearing).
    """
    def __init__(self, dim, num_heads=12, mlp_ratio=4., la=True, cond_mode="align"):
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-8)
        self.cond_mode = cond_mode
        self.norm1 = norm(dim)
        self.self_attn = (partial(LinearAttention2, eps=1e-8) if la else Attention)(
            dim, num_heads=num_heads, qkv_bias=True)
        self.norm_c = norm(dim)
        if cond_mode == "global":
            self.cross = CrossAttention(dim, num_heads)
        else:
            self.norm_ref = norm(dim)
            self.align_proj = Mlp(in_features=dim * 2, hidden_features=int(dim * mlp_ratio),
                                  out_features=dim, act_layer=nn.GELU)
        self.gate = nn.Parameter(torch.ones(1) * 1.5)     # OPEN init (tanh1.5=0.9): let conditioning contribute
        self.norm2 = norm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)

    def forward(self, x, ref=None, attn_mask=None):
        a = self.self_attn(self.norm1(x), attn_mask=attn_mask)
        x = x + (a[0] if isinstance(a, tuple) else a)
        if ref is not None:
            if self.cond_mode == "global":
                x = x + torch.tanh(self.gate) * self.cross(self.norm_c(x), ref)
            else:
                P = ref.shape[1]                                   # reference patch tokens
                xp = x[:, -P:, :]                                  # decoder patch tokens (last P), aligned 1:1
                delta = self.align_proj(torch.cat([self.norm_c(xp), self.norm_ref(ref)], dim=-1))
                x = torch.cat([x[:, :-P, :], xp + torch.tanh(self.gate) * delta], dim=1)
        x = x + self.mlp(self.norm2(x))
        return x

class RefCondDinomaly(nn.Module):
    def __init__(self, device, backbone_path, la=True, dropout=0.4, cond_mode="align"):
        super().__init__()
        self.enc = load_encoder(backbone_path).to(device).eval()
        self.nreg = self.enc.num_register_tokens
        for p in self.enc.parameters():
            p.requires_grad_(False)
        dim = 768
        self.cond_mode = cond_mode
        self.bottleneck = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 256), nn.Dropout(dropout)),
            nn.Sequential(nn.Linear(256, dim * 4), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(dim * 4, dim), nn.Dropout(dropout))])
        # reference token projector (frozen-encoder ref feats -> KV space)
        self.ref_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.decoder = nn.ModuleList([CondDecoderBlock(dim, 12, la=la, cond_mode=cond_mode) for _ in range(8)])
        self.gauss = get_gaussian_kernel(5, 4).to(device)
        self.to(device); self.device = device

    @torch.no_grad()
    def enc_layers(self, x):
        x = self.enc.prepare_tokens(x)
        en = []
        for i, blk in enumerate(self.enc.blocks):
            if i > TARGET[-1]:
                break
            x = blk(x)
            if i in TARGET:
                en.append(x)
        return en

    def fuse(self, feats):
        return torch.stack(feats, 1).mean(1)

    def ref_tokens(self, ref_img):
        """reference image -> frozen encoder -> fused patch tokens -> projected KV [B,N,C]."""
        return self.ref_tokens_from(self.enc_layers(ref_img))

    def ref_tokens_from(self, ref_en):
        f = self.fuse([ref_en[i] for i in FUSE_B])[:, 1 + self.nreg:, :]   # drop cls+reg
        return self.ref_proj(f)

    def decode(self, en_clean, ref_en=None, corrupt=None):
        """trainable path from PRECOMPUTED frozen-encoder layers (no encoder forward here)."""
        side = int(math.sqrt(en_clean[0].shape[1] - 1 - self.nreg))
        dec_src, _ = (corrupt(en_clean, side) if corrupt is not None else (en_clean, None))
        z = self.fuse([dec_src[i] for i in FUSE_B]).detach()
        for blk in self.bottleneck:
            z = blk(z)
        ref = self.ref_tokens_from(ref_en) if ref_en is not None else None
        for blk in self.decoder:
            z = blk(z, ref=ref)
        de_full = z
        en = [self.fuse([en_clean[i] for i in g])[:, 1 + self.nreg:, :] for g in FUSE_E]
        de = [de_full[:, 1 + self.nreg:, :], de_full[:, 1 + self.nreg:, :]]
        en = [e.permute(0, 2, 1).reshape(e.shape[0], -1, side, side) for e in en]
        de = [d.permute(0, 2, 1).reshape(d.shape[0], -1, side, side) for d in de]
        return en, de

    def forward(self, x_img, ref_img=None, corrupt=None):
        """
        Reconstruct the CLEAN encoder features of x_img, conditioned on the reference.
        corrupt: optional fn(en_list, side)->(corrupted_en_list, mask) applied ONLY to the decoder
        input path (pseudo-anomaly); the reconstruction TARGET stays the clean features. This forces
        the decoder to use the reference to normalize/inpaint -> genuine reference-assisted recon.
        """
        en_clean = self.enc_layers(x_img)                      # target (clean)
        ref_en = self.enc_layers(ref_img) if ref_img is not None else None
        en, de = self.decode(en_clean, ref_en=ref_en, corrupt=corrupt)
        return en, de, None

def feature_erase(en_list, nreg, side, p_erase=0.5, frac=0.15, bg_mode="border", ratio=None):
    """Simulate Missing by corrupting patch tokens (shared mask across layers).

    ratio=None: corrupt a contiguous random square block covering `frac` of the map.
    ratio=r (0..1): RANDOMLY (non-contiguous) corrupt a fraction r of ALL patch tokens. This is the
      knob to force reference reliance: at r->1 nearly every query token is gone, so the decoder cannot
      copy the query and MUST predict the normal features from the position-aligned reference -> the
      reference becomes load-bearing at both train AND inference. r=1.0 == pure reference-driven recon.

    bg_mode="zero": zero the corrupted tokens (old behaviour; a decoder trained on zeros copies real
      background tokens at inference -> inert). bg_mode="border": replace with background tokens sampled
      from the outer border ring, matching a real Missing region (object -> background).
    """
    if random.random() > p_erase:
        return en_list, None
    B = en_list[0].shape[0]
    mask = torch.ones(B, side * side, device=en_list[0].device)   # 1 = keep, 0 = corrupted
    blk = []
    for b in range(B):
        if ratio is not None:
            k = int(round(ratio * side * side))
            idx = torch.randperm(side * side, device=en_list[0].device)[:k].tolist()
        else:
            h = int(side * (frac ** 0.5)); w = h
            y = random.randint(0, side - h); x = random.randint(0, side - w)
            idx = [(y + i) * side + (x + j) for i in range(h) for j in range(w)]
        mask[b, idx] = 0; blk.append(idx)
    # border-ring indices = background pool (2-token-wide frame)
    ring = [r * side + c for r in range(side) for c in range(side)
            if r < 2 or r >= side - 2 or c < 2 or c >= side - 2]
    ring_t = torch.tensor(ring, device=en_list[0].device)
    out = []
    for e in en_list:
        cls_reg = e[:, :1 + nreg, :]; patch = e[:, 1 + nreg:, :].clone()
        for b in range(B):
            idx = blk[b]
            if bg_mode == "border":
                sel = ring_t[torch.randint(len(ring), (len(idx),), device=patch.device)]
                patch[b, idx, :] = patch[b, sel, :]        # paste sampled background tokens
            else:
                patch[b, idx, :] = 0
        out.append(torch.cat([cls_reg, patch], 1))
    return out, mask
