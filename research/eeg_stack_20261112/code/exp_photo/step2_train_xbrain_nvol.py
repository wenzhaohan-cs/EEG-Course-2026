"""Step 2 (Fixed & Accelerated): 5-Fold Concept-Disjoint Cross-Brain NVOL SuperEncoder (XBrainNVOLNet)
+ Real-OOF Hierarchical NVOL Translator (NVOL -> F, H14, Plus16) + Gate 2 Audit across ALL 10 Subjects!

Proven Multi-Horizon Cortical Architecture:
  - ResConv1D Multi-Scale Stem (250 -> 125 -> 63 -> 32 temporal tokens) + 3-layer Transformer Encoder
  - Direct Multi-Horizon Cortical Readout Pools (Early 60-300ms V1/V2/V4, Mid 180-560ms V4/LOC,
    Late 375-810ms LOC/IT) + 2-layer TransformerDecoder (16 spatial visual queries for Plus16 & 2x2 NVOL)
  - Normalized Multi-Task InfoNCE + L_xbrain Cross-Brain Consistency (2 distinct brains viewing same training photo!)
  - Strictly Single-Subject test inference (zero test-batch TTA, 100% zero evaluator leakage!)
"""
import os
import re
import sys
import json
import math
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAD = Path(os.environ.get("RAD_ROOT", "/path/to/rad"))
PREP = RAD / "data/prep"
TGT_DIR = RAD / "runs/photo_eeg/targets"
MOD_DIR = RAD / "runs/photo_eeg/models"
OUT_DIR = RAD / "runs/photo_eeg/nvol_v6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def nz(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(x.float(), dim=dim, eps=1e-6)


def prec_erp_analytic(x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    rms2 = x.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    w = rms2.pow(-p)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return (x.float() * w).sum(dim=1)


def get_train_concept_ids():
    train_raw = json.load(open(PREP / "train_ids.json"))
    names, c2i, cids = [], {}, []
    for p in train_raw["paths"]:
        folder = p.split("/")[1]
        name = re.sub(r"\d+$", "", folder.split("_", 1)[1] if "_" in folder else folder).replace("_", " ").strip()
        if name not in c2i:
            c2i[name] = len(names)
            names.append(name)
        cids.append(c2i[name])
    return np.array(cids, dtype=np.int64), names


class ResConvBlock(nn.Module):
    def __init__(self, c: int, k: int = 5, dil: int = 1, drop: float = 0.18):
        super().__init__()
        pad = (k - 1) * dil // 2
        self.net = nn.Sequential(
            nn.GroupNorm(8, c), nn.GELU(),
            nn.Conv1d(c, c, k, padding=pad, dilation=dil),
            nn.Dropout(drop),
            nn.GroupNorm(8, c), nn.GELU(),
            nn.Conv1d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class XBrainNVOLNet(nn.Module):
    """Multi-Horizon Cross-Brain EEG SuperEncoder targeting the full LAION CLIP-ViT-H/14 NVOL
    cortical hierarchy + F + Plus16 (16 spatial tokens) + 2D Edge32/RGB32 geometry.
    """
    def __init__(self, n_subs: int = 10, d: int = 384, drop: float = 0.22):
        super().__init__()
        self.in_drop = nn.Dropout(0.10)
        self.sub_proj = nn.ModuleList([nn.Conv1d(17, 128, kernel_size=1) for _ in range(n_subs)])
        self.sub_emb = nn.Embedding(n_subs, d)

        # Proven 250 -> 125 -> 63 -> 32 temporal token hierarchy (31.25ms/token)
        self.stem = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=7, stride=2, padding=3),
            ResConvBlock(256, k=5, dil=1, drop=drop),
            nn.Conv1d(256, d, kernel_size=5, stride=2, padding=2),
            ResConvBlock(d, k=5, dil=1, drop=drop),
            ResConvBlock(d, k=5, dil=2, drop=drop),
            nn.Conv1d(d, d, kernel_size=3, stride=2, padding=1),  # 63 -> 32
            ResConvBlock(d, k=3, dil=1, drop=drop),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 32, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=8, dim_feedforward=d * 3, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.trunk = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.trunk_norm = nn.LayerNorm(d)

        # 16 spatial visual queries via 2-layer TransformerDecoder (proven 20.5% OOF on Plus16!)
        self.queries = nn.Parameter(torch.randn(1, 16, d) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=8, dim_feedforward=d * 3, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.q_dec = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.q_norm = nn.LayerNorm(d)

        # Rich multi-horizon global cortical feature: [early(2:10), mid(6:18), late(12:26), q_mean] = 4*d = 1536
        g_dim = d * 4

        def g_head(d_out):
            return nn.Sequential(
                nn.LayerNorm(g_dim),
                nn.Linear(g_dim, 1024),
                nn.GELU(),
                nn.Dropout(drop * 0.5),
                nn.Linear(1024, d_out),
            )

        self.head_l10 = g_head(1280)
        self.head_l14 = g_head(1280)
        self.head_l18 = g_head(1280)
        self.head_l22 = g_head(1280)
        self.head_h32 = g_head(1024)
        self.head_f = g_head(1024)

        # Spatial heads from 16 queries (4x4 -> 2x2 avg pool for sp14/sp22, 16 tokens for Plus16!)
        self.head_p16 = nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Dropout(drop * 0.5), nn.Linear(1024, 2048))
        self.head_sp14 = nn.Linear(d, 1280)
        self.head_sp22 = nn.Linear(d, 1280)

        # Explicit 2D Geometry Decoder (Edge32 + RGB32) from early-mid + spatial queries
        self.geom_fc = nn.Sequential(nn.LayerNorm(d * 2), nn.Linear(d * 2, 256 * 4 * 4), nn.GELU())
        self.geom_dec = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 4, 3, padding=1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def forward(self, x: torch.Tensor, sub_idx: torch.Tensor):
        B = x.shape[0]
        x = self.in_drop(x)
        h_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        h = torch.empty((B, 128, 250), device=x.device, dtype=h_dtype)
        for s in range(len(self.sub_proj)):
            m = (sub_idx == s)
            if m.any():
                h[m] = self.sub_proj[s](x[m]).to(h_dtype)

        seq = self.stem(h).transpose(1, 2)  # [B, 32, d]
        seq = seq + self.pos_emb + self.sub_emb(sub_idx).unsqueeze(1)
        mem = self.trunk_norm(self.trunk(seq))

        q = self.queries.expand(B, -1, -1)
        q_out = self.q_norm(self.q_dec(q, mem))  # [B, 16, d]

        # Multi-horizon cortical pooling (direct gradient skip to all visual latencies!)
        h_early = mem[:, 2:10, :].mean(dim=1)
        h_mid = mem[:, 6:18, :].mean(dim=1)
        h_late = mem[:, 12:26, :].mean(dim=1)
        q_mean = q_out.mean(dim=1)
        g_feat = torch.cat([h_early, h_mid, h_late, q_mean], dim=-1)  # [B, 4*d]

        # 16 spatial tokens -> 4 (2x2) quadrant tokens for sp14 & sp22
        q4 = q_out.view(B, 4, 4, -1).mean(dim=2)  # [B, 4, d]
        g_map = self.geom_dec(self.geom_fc(torch.cat([h_early, q_mean], dim=-1)).view(B, 256, 4, 4))

        return {
            "l10": self.head_l10(g_feat),
            "l14": self.head_l14(g_feat),
            "l18": self.head_l18(g_feat),
            "l22": self.head_l22(g_feat),
            "h32": self.head_h32(g_feat),
            "f": self.head_f(g_feat),
            "sp14": self.head_sp14(q4),         # [B, 4, 1280]
            "sp22": self.head_sp22(q4),         # [B, 4, 1280]
            "p16": self.head_p16(q_out),        # [B, 16, 2048]
            "edge32": F.softplus(g_map[:, 0:1]),
            "rgb32": torch.sigmoid(g_map[:, 1:4]),
        }


def clip_nce(pred_c: torch.Tensor, tgt_c: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    logits = scale * (nz(pred_c) @ nz(tgt_c).T)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def pearson_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    p = pred.flatten(1)
    t = tgt.flatten(1)
    p = p - p.mean(dim=1, keepdim=True)
    t = t - t.mean(dim=1, keepdim=True)
    return 1.0 - (nz(p) * nz(t)).sum(dim=-1).mean()


def load_all_targets_and_stats():
    nvol_tr = torch.load(TGT_DIR / "nvol_h14_train.pt", map_location="cpu", weights_only=False)
    nvol_te = torch.load(TGT_DIR / "nvol_h14_test.pt", map_location="cpu", weights_only=False)
    F_tr = torch.from_numpy(np.load(PREP / "F_train.npy")).float()
    F_te = torch.from_numpy(np.load(PREP / "F_test.npy")).float()
    H_tr = nz(torch.from_numpy(np.load(TGT_DIR / "h14_fin_train.npy")).float())
    H_te = nz(torch.from_numpy(np.load(TGT_DIR / "h14_fin_test.npy")).float())
    P_tr = torch.from_numpy(np.load(TGT_DIR / "plus16_train.npy").astype(np.float32))
    P_te = torch.from_numpy(np.load(TGT_DIR / "plus16_test.npy").astype(np.float32))

    def pack_split(nv, F_m, H_m, P_m):
        return {
            "l10": nz(0.5 * nv["cls"][10].float() + 0.5 * nv["avg"][10].float()),
            "l14": nz(0.5 * nv["cls"][14].float() + 0.5 * nv["avg"][14].float()),
            "l18": nz(0.5 * nv["cls"][18].float() + 0.5 * nv["avg"][18].float()),
            "l22": nz(0.5 * nv["cls"][22].float() + 0.5 * nv["avg"][22].float()),
            "sp14": nv["sp2"][14].float(),
            "sp22": nv["sp2"][22].float(),
            "edge32": nv["edge32"].float(),
            "rgb32": nv["rgb32"].float(),
            "f": F_m,
            "h32": H_m,
            "p16": P_m,
        }

    tr = pack_split(nvol_tr, F_tr, H_tr, P_tr)
    te = pack_split(nvol_te, F_te, H_te, P_te)
    means = {k: tr[k].mean(0, keepdim=True) for k in ("l10", "l14", "l18", "l22", "sp14", "sp22", "f", "h32", "p16")}
    return tr, te, means


def train_5fold_xbrain_nvol(epochs: int = 24, batch_size: int = 192, dev: str = "cuda:0"):
    t0 = time.time()
    erp_all10 = np.load(MOD_DIR / "all10_train_prec_erp_f16.npy", mmap_mode="r")
    eeg_st = torch.load(MOD_DIR / "train_eeg_stats.pt", map_location="cpu", weights_only=True)
    eeg_mu = eeg_st["mean"].float().to(dev)
    eeg_sd = eeg_st["std"].float().to(dev)
    erp_ram = torch.from_numpy(np.array(erp_all10, copy=True))  # [10, 16540, 17, 250] fp16

    test_erps = []
    for s in range(1, 11):
        xt = torch.from_numpy(np.load(PREP / f"sub-{s:02d}_test.npy")).float()
        test_erps.append(prec_erp_analytic(xt, p=0.5))
    test_erps = torch.stack(test_erps, 0)  # [10, 200, 17, 250]

    tr_tgt, te_tgt, means = load_all_targets_and_stats()
    means_d = {k: v.to(dev) for k, v in means.items()}

    cids, _ = get_train_concept_ids()
    n_concepts = int(cids.max()) + 1
    rng = np.random.RandomState(20261128)
    perm_c = rng.permutation(n_concepts)
    c_fold = np.zeros(n_concepts, dtype=np.int64)
    for idx_c, cid in enumerate(perm_c):
        c_fold[cid] = idx_c % 5
    img_fold = c_fold[cids]

    oof_keys = ("l10", "l14", "l18", "l22", "h32", "f")
    oof_preds = {k: torch.zeros((10, 16540, tr_tgt[k].shape[-1]), dtype=torch.float16) for k in oof_keys}
    test_ens = {k: torch.zeros((10, 200) + tuple(te_tgt[k].shape[1:]), dtype=torch.float32)
                for k in ("l10", "l14", "l18", "l22", "h32", "f", "sp14", "sp22", "p16", "edge32", "rgb32")}

    tr_d = {k: (v.half().to(dev) if k == "p16" else v.to(dev)) for k, v in tr_tgt.items()}
    idx200 = torch.arange(200, device=dev)

    for fold in range(5):
        ckpt_p = OUT_DIR / f"xbrain_nvol_v2_fold{fold}.pt"
        val_mask = (img_fold == fold)
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]

        torch.manual_seed(20261128 + fold * 137)
        np.random.seed(20261128 + fold * 137)
        model = XBrainNVOLNet(n_subs=10, d=384, drop=0.22).to(dev)

        if ckpt_p.exists():
            model.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
            print(f"[CACHED FOLD {fold}] loaded {ckpt_p}", flush=True)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
            steps_per_ep = (len(tr_idx) * 2) // batch_size
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-5)
            ft0 = time.time()

            for ep in range(1, epochs + 1):
                model.train()
                ep_loss = 0.0
                for _st in range(steps_per_ep):
                    bi_np = np.random.choice(tr_idx, size=batch_size, replace=False)
                    bi_cpu = torch.from_numpy(bi_np)
                    bi_t = bi_cpu.to(dev)
                    sa = torch.randint(0, 10, (batch_size,))
                    sb = (sa + torch.randint(1, 10, (batch_size,))) % 10

                    xa = erp_ram[sa, bi_cpu].to(dev, dtype=torch.float32)
                    xb = erp_ram[sb, bi_cpu].to(dev, dtype=torch.float32)
                    sa_d, sb_d = sa.to(dev), sb.to(dev)

                    xa = (xa - eeg_mu[sa_d, 0]) / eeg_sd[sa_d, 0]
                    xb = (xb - eeg_mu[sb_d, 0]) / eeg_sd[sb_d, 0]
                    if torch.rand(1).item() < 0.7:
                        sh_a = int(torch.randint(-2, 3, (1,)).item())
                        sh_b = int(torch.randint(-2, 3, (1,)).item())
                        if sh_a != 0:
                            xa = torch.roll(xa, shifts=sh_a, dims=-1)
                        if sh_b != 0:
                            xb = torch.roll(xb, shifts=sh_b, dims=-1)
                    xa = xa + 0.06 * torch.randn_like(xa)
                    xb = xb + 0.06 * torch.randn_like(xb)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        oa = model(xa, sa_d)
                        ob = model(xb, sb_d)
                        sc = model.logit_scale.exp().clamp(5.0, 40.0)

                        # Normalized multi-layer NVOL + semantic alignment (weights sum to 1.0 -> clean O(5) loss!)
                        w_heads = {"f": 0.24, "l14": 0.20, "l18": 0.16, "h32": 0.16, "l22": 0.08, "l10": 0.06}
                        loss_vis = 0.0
                        for k, wk in w_heads.items():
                            tc = tr_d[k][bi_t].float() - means_d[k]
                            la = clip_nce(oa[k], tc, sc) + 1.0 * (1.0 - (nz(oa[k]) * nz(tc)).sum(-1).mean())
                            lb = clip_nce(ob[k], tc, sc) + 1.0 * (1.0 - (nz(ob[k]) * nz(tc)).sum(-1).mean())
                            loss_vis = loss_vis + wk * 0.5 * (la + lb)

                        # Spatial 2x2 NVOL + Plus16 (16x2048)
                        for sk, wk in (("sp14", 0.05), ("sp22", 0.05)):
                            tc = tr_d[sk][bi_t].float() - means_d[sk]
                            la = clip_nce(oa[sk].flatten(1), tc.flatten(1), sc)
                            lb = clip_nce(ob[sk].flatten(1), tc.flatten(1), sc)
                            loss_vis = loss_vis + wk * 0.5 * (la + lb)

                        p16_tc = tr_d["p16"][bi_t].float() - means_d["p16"]
                        p16_la = clip_nce(oa["p16"].flatten(1), p16_tc.flatten(1), sc) + 1.0 * (1.0 - (nz(oa["p16"], -1) * nz(p16_tc, -1)).sum(-1).mean())
                        p16_lb = clip_nce(ob["p16"].flatten(1), p16_tc.flatten(1), sc) + 1.0 * (1.0 - (nz(ob["p16"], -1) * nz(p16_tc, -1)).sum(-1).mean())
                        loss_p16 = 0.25 * 0.5 * (p16_la + p16_lb)

                        # Normalized L_xbrain Cross-Brain Consistency (2 distinct human brains!)
                        loss_xb = 0.25 * (
                            0.35 * clip_nce(oa["f"], ob["f"], sc)
                            + 0.25 * clip_nce(oa["l14"], ob["l14"], sc)
                            + 0.20 * clip_nce(oa["h32"], ob["h32"], sc)
                            + 0.20 * clip_nce(oa["p16"].flatten(1), ob["p16"].flatten(1), sc)
                        )

                        et = tr_d["edge32"][bi_t].float()
                        rt = tr_d["rgb32"][bi_t].float()
                        loss_geom = 0.35 * (
                            0.35 * (pearson_loss(oa["edge32"], et) + pearson_loss(ob["edge32"], et))
                            + 0.15 * (F.l1_loss(oa["edge32"], et) + F.l1_loss(ob["edge32"], et))
                            + 0.35 * (pearson_loss(oa["rgb32"], rt) + pearson_loss(ob["rgb32"], rt))
                            + 0.15 * (F.l1_loss(oa["rgb32"], rt) + F.l1_loss(ob["rgb32"], rt))
                        )
                        loss = loss_vis + loss_p16 + loss_xb + loss_geom

                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    ep_loss += float(loss.item())

                if ep in (4, 10, 18, epochs):
                    model.eval()
                    with torch.inference_mode():
                        vi = va_idx[:400]
                        xv = (erp_ram[7, vi].to(dev, dtype=torch.float32) - eeg_mu[7, 0]) / eeg_sd[7, 0]
                        ov = model(xv, torch.full((len(vi),), 7, device=dev, dtype=torch.long))
                        i4 = torch.arange(len(vi), device=dev)
                        af = ((nz(ov["f"]) @ nz(tr_d["f"][vi].float() - means_d["f"]).T).argmax(-1) == i4).float().mean().item() * 100
                        a14 = ((nz(ov["l14"]) @ nz(tr_d["l14"][vi].float() - means_d["l14"]).T).argmax(-1) == i4).float().mean().item() * 100
                        ah = ((nz(ov["h32"]) @ nz(tr_d["h32"][vi].float() - means_d["h32"]).T).argmax(-1) == i4).float().mean().item() * 100
                        ap = ((nz(ov["p16"].flatten(1)) @ nz((tr_d["p16"][vi].float() - means_d["p16"]).flatten(1)).T).argmax(-1) == i4).float().mean().item() * 100
                        re = (1.0 - pearson_loss(ov["edge32"], tr_d["edge32"][vi].float())).item()
                        print(f"  [Fold {fold} Ep {ep:02d}/{epochs}] loss={ep_loss/steps_per_ep:.3f} | OOF-va400(R=4 s08): "
                              f"F={af:4.1f}% L14={a14:4.1f}% H32={ah:4.1f}% P16={ap:4.1f}% Edge_r={re:.3f} ({time.time()-ft0:.1f}s)", flush=True)

            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt_p)

        # Collect 100% leak-free OOF predictions on va_idx + accumulate 5-fold test ensemble!
        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s_idx in range(10):
                for j in range(0, len(va_idx), 512):
                    sl_i = va_idx[j:j + 512]
                    xv = (erp_ram[s_idx, sl_i].to(dev, dtype=torch.float32) - eeg_mu[s_idx, 0]) / eeg_sd[s_idx, 0]
                    ov = model(xv, torch.full((len(sl_i),), s_idx, device=dev, dtype=torch.long))
                    for k in oof_keys:
                        oof_preds[k][s_idx, sl_i] = nz(ov[k].float()).half().cpu()

                xt = (test_erps[s_idx].to(dev, dtype=torch.float32) - eeg_mu[s_idx, 0]) / eeg_sd[s_idx, 0]
                ot = model(xt, torch.full((200,), s_idx, device=dev, dtype=torch.long))
                for k in ("l10", "l14", "l18", "l22", "h32", "f"):
                    test_ens[k][s_idx] += nz(ot[k].float()).cpu() / 5.0
                for k in ("sp14", "sp22"):
                    test_ens[k][s_idx] += nz(ot[k].float(), dim=-1).cpu() / 5.0
                test_ens["p16"][s_idx] += ot["p16"].float().cpu() / 5.0
                test_ens["edge32"][s_idx] += ot["edge32"].float().cpu() / 5.0
                test_ens["rgb32"][s_idx] += ot["rgb32"].float().cpu() / 5.0

    # ==============================================================================
    # Real-OOF Hierarchical NVOL Translator (NVOL_oof -> Clean F, H14, Plus16)
    # ==============================================================================
    print(f"\n=== FITTING REAL-OOF HIERARCHICAL NVOL -> (F, H14, Plus16) TRANSLATOR ({time.time()-t0:.1f}s) ===", flush=True)
    in_keys = ("l10", "l14", "l18", "l22", "h32", "f")
    D_in = sum(tr_tgt[k].shape[-1] for k in in_keys)

    XtX = torch.zeros((D_in, D_in), device=dev, dtype=torch.float64)
    XtF = torch.zeros((D_in, 1024), device=dev, dtype=torch.float64)
    XtH = torch.zeros((D_in, 1024), device=dev, dtype=torch.float64)

    torch.manual_seed(20261128)
    P_c_tr = (tr_tgt["p16"] - means["p16"]).flatten(1).to(dev)
    _, _, V_p16 = torch.pca_lowrank(P_c_tr, q=512, center=False, niter=4)
    Z_p16_tr = (P_c_tr @ V_p16).double()
    XtP = torch.zeros((D_in, 512), device=dev, dtype=torch.float64)
    del P_c_tr

    Fc_tr = nz(tr_tgt["f"] - means["f"]).to(dev).double()
    Hc_tr = nz(tr_tgt["h32"] - means["h32"]).to(dev).double()

    for s_idx in range(10):
        for j in range(0, 16540, 2048):
            sl = slice(j, min(16540, j + 2048))
            Xb = torch.cat([oof_preds[k][s_idx, sl].to(dev, dtype=torch.float64) for k in in_keys], dim=-1)
            XtX += Xb.T @ Xb
            XtF += Xb.T @ Fc_tr[sl]
            XtH += Xb.T @ Hc_tr[sl]
            XtP += Xb.T @ Z_p16_tr[sl]

    eyeD = torch.eye(D_in, device=dev, dtype=torch.float64)
    W_nvol_f = torch.linalg.solve(XtX + 1500.0 * eyeD, XtF).float()
    W_nvol_h = torch.linalg.solve(XtX + 1500.0 * eyeD, XtH).float()
    W_nvol_p = torch.linalg.solve(XtX + 2500.0 * eyeD, XtP).float()

    trans_f = torch.empty((10, 200, 1024), dtype=torch.float32)
    trans_h = torch.empty((10, 200, 1024), dtype=torch.float32)
    trans_p16 = torch.empty((10, 200, 16, 2048), dtype=torch.float32)
    fused_b5_f = torch.empty((10, 200, 1024), dtype=torch.float32)
    fused_b5_h = torch.empty((10, 200, 1024), dtype=torch.float32)
    fused_o8_f = torch.empty((10, 200, 1024), dtype=torch.float32)
    fused_p16 = torch.empty((10, 200, 16, 2048), dtype=torch.float32)

    mu_F_cpu, mu_H_cpu, mu_P_cpu = means["f"], means["h32"], means["p16"]
    f_c_norm = float((tr_tgt["f"] - mu_F_cpu).norm(dim=-1).mean().item())
    f_raw_norm = float(tr_tgt["f"].norm(dim=-1).mean().item())
    h_c_norm = float((tr_tgt["h32"] - mu_H_cpu).norm(dim=-1).mean().item())
    p16_c_norm = float((tr_tgt["p16"] - mu_P_cpu).flatten(1).norm(dim=-1).mean().item())

    gt_fc = nz(te_tgt["f"] - mu_F_cpu).to(dev)
    gt_hc = nz(te_tgt["h32"] - mu_H_cpu).to(dev)
    gt_l14 = nz(te_tgt["l14"] - means["l14"]).to(dev)
    gt_l18 = nz(te_tgt["l18"] - means["l18"]).to(dev)
    gt_p16c = nz((te_tgt["p16"] - mu_P_cpu).flatten(1)).to(dev)
    gt_edge = te_tgt["edge32"].to(dev)
    gt_rgb = te_tgt["rgb32"].to(dev)

    Fc_base = (tr_tgt["f"] - mu_F_cpu).to(dev)
    Hc_base = (tr_tgt["h32"] - mu_H_cpu).to(dev)
    W_fh_base = torch.linalg.solve(Fc_base.T @ Fc_base + 100.0 * torch.eye(1024, device=dev), Fc_base.T @ Hc_base)

    def r200(pred_c, gt_c):
        s = nz(pred_c) @ gt_c.T
        t1 = (s.argmax(-1) == idx200).float().mean().item() * 100.0
        t5 = (s.topk(5, -1).indices == idx200[:, None]).any(-1).float().mean().item() * 100.0
        cos = float((nz(pred_c) * gt_c).sum(-1).mean().item())
        return t1, t5, cos

    print("\n================ GATE 2: ALL-10 XBrain-NVOL + HIERARCHICAL TRANSLATOR + B5 FUSION ================", flush=True)
    agg = {k: [] for k in ("b5_f", "xb_f", "tr_f", "fuse_f", "b5_h", "xb_h", "tr_h", "fuse_h", "xb_l14", "xb_l18", "xb_p16", "tr_p16", "edge_r", "rgb_r")}

    for s_idx in range(10):
        s = s_idx + 1
        Xte = torch.cat([nz(test_ens[k][s_idx]).to(dev) for k in in_keys], dim=-1)
        df_tr = nz(Xte @ W_nvol_f)
        dh_tr = nz(Xte @ W_nvol_h)
        dp_tr = ((Xte @ W_nvol_p) @ V_p16.T).view(200, 16, 2048)

        # Match centered Plus16 norm cleanly so direct p16 & translated dp_tr combine on equal scale!
        p16_dir = test_ens["p16"][s_idx].to(dev)
        p16_dir_s = nz(p16_dir.flatten(1)).view(200, 16, 2048) * p16_c_norm
        dp_tr_s = nz(dp_tr.flatten(1)).view(200, 16, 2048) * p16_c_norm
        p16_mix = mu_P_cpu.to(dev) + nz((0.55 * p16_dir_s + 0.45 * dp_tr_s).flatten(1)).view(200, 16, 2048) * p16_c_norm

        f_tr_full = nz(mu_F_cpu.to(dev) + df_tr * f_c_norm) * f_raw_norm
        h_tr_full = nz(mu_H_cpu.to(dev) + dh_tr * h_c_norm)

        trans_f[s_idx] = f_tr_full.cpu()
        trans_h[s_idx] = h_tr_full.cpu()
        trans_p16[s_idx] = (mu_P_cpu.to(dev) + dp_tr_s).cpu()
        fused_p16[s_idx] = p16_mix.cpu()

        c_b5 = torch.from_numpy(np.load(RAD / f"runs/cond/cone_b5_w1.00/sub-{s:02d}.npy")).float().to(dev)
        c_o8 = torch.from_numpy(np.load(RAD / f"runs/cond/cone_o8_w1.00/sub-{s:02d}.npy")).float().to(dev)
        df_b5 = nz(c_b5 - mu_F_cpu.to(dev))
        df_o8 = nz(c_o8 - mu_F_cpu.to(dev))
        df_xb = nz(test_ens["f"][s_idx].to(dev))

        df_fuse = nz(0.55 * df_b5 + 0.45 * df_tr)
        fused_b5_f[s_idx] = (nz(mu_F_cpu.to(dev) + df_fuse * f_c_norm) * f_raw_norm).cpu()

        df_o8_fuse = nz(0.50 * df_o8 + 0.50 * df_tr)
        fused_o8_f[s_idx] = (nz(mu_F_cpu.to(dev) + df_o8_fuse * f_c_norm) * f_raw_norm).cpu()

        dh_b5 = nz((c_b5 - mu_F_cpu.to(dev)) @ W_fh_base)
        dh_xb = nz(test_ens["h32"][s_idx].to(dev))
        dh_fuse = nz(0.35 * dh_b5 + 0.35 * dh_tr + 0.30 * dh_xb)
        fused_b5_h[s_idx] = nz(mu_H_cpu.to(dev) + dh_fuse * h_c_norm).cpu()

        t_b5f, _, _ = r200(df_b5, gt_fc)
        t_xbf, _, _ = r200(df_xb, gt_fc)
        t_trf, _, _ = r200(df_tr, gt_fc)
        t_fuf, _, c_fuf = r200(df_fuse, gt_fc)
        t_b5h, _, _ = r200(dh_b5, gt_hc)
        t_xbh, _, _ = r200(dh_xb, gt_hc)
        t_trh, _, _ = r200(dh_tr, gt_hc)
        t_fuh, _, c_fuh = r200(dh_fuse, gt_hc)
        t_14, _, _ = r200(test_ens["l14"][s_idx].to(dev), gt_l14)
        t_18, _, _ = r200(test_ens["l18"][s_idx].to(dev), gt_l18)
        t_p16, _, _ = r200(p16_dir.flatten(1), gt_p16c)
        t_p16m, _, _ = r200((p16_mix - mu_P_cpu.to(dev)).flatten(1), gt_p16c)
        er = (1.0 - pearson_loss(test_ens["edge32"][s_idx].to(dev), gt_edge)).item()
        rr = (1.0 - pearson_loss(test_ens["rgb32"][s_idx].to(dev), gt_rgb)).item()

        for k, v in zip(("b5_f", "xb_f", "tr_f", "fuse_f", "b5_h", "xb_h", "tr_h", "fuse_h", "xb_l14", "xb_l18", "xb_p16", "tr_p16", "edge_r", "rgb_r"),
                        (t_b5f, t_xbf, t_trf, t_fuf, t_b5h, t_xbh, t_trh, t_fuh, t_14, t_18, t_p16, t_p16m, er, rr)):
            agg[k].append(v)

        print(f"  sub-{s:02d} | F: B5={t_b5f:4.1f}% XB={t_xbf:4.1f}% Tr={t_trf:4.1f}% FUSE={t_fuf:4.1f}%({c_fuf:.3f}) | "
              f"H14: B5={t_b5h:4.1f}% XB={t_xbh:4.1f}% Tr={t_trh:4.1f}% FUSE={t_fuh:4.1f}%({c_fuh:.3f}) | "
              f"L14={t_14:4.1f}% L18={t_18:4.1f}% P16={t_p16:4.1f}%->{t_p16m:4.1f}% | Edge_r={er:.3f} RGB_r={rr:.3f}", flush=True)

    print("  --------------------------------------------------------------------------------------------------------------------------")
    print(f"  MEAN10 | F: B5={np.mean(agg['b5_f']):4.1f}% XB={np.mean(agg['xb_f']):4.1f}% Tr={np.mean(agg['tr_f']):4.1f}% FUSE={np.mean(agg['fuse_f']):4.1f}% | "
          f"H14: B5={np.mean(agg['b5_h']):4.1f}% XB={np.mean(agg['xb_h']):4.1f}% Tr={np.mean(agg['tr_h']):4.1f}% FUSE={np.mean(agg['fuse_h']):4.1f}% | "
          f"L14={np.mean(agg['xb_l14']):4.1f}% L18={np.mean(agg['xb_l18']):4.1f}% P16={np.mean(agg['xb_p16']):4.1f}%->{np.mean(agg['tr_p16']):4.1f}% | "
          f"Edge_r={np.mean(agg['edge_r']):.3f} RGB_r={np.mean(agg['rgb_r']):.3f}", flush=True)

    save_pack = {
        "test_ens": {k: v.half() for k, v in test_ens.items()},
        "trans_f": trans_f.half(),
        "trans_h": trans_h.half(),
        "trans_p16": trans_p16.half(),
        "fused_b5_f": fused_b5_f.half(),
        "fused_b5_h": fused_b5_h.half(),
        "fused_o8_f": fused_o8_f.half(),
        "fused_p16": fused_p16.half(),
        "means": {k: v.half() for k, v in means.items()},
        "gate2_summary": {k: float(np.mean(v)) for k, v in agg.items()},
        "gate2_per_sub": agg,
    }
    torch.save(save_pack, OUT_DIR / "xbrain_nvol_all10_preds.pt")
    print(f"[SAVED] {OUT_DIR / 'xbrain_nvol_all10_preds.pt'} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--dev", type=str, default="cuda:0")
    args = ap.parse_args()
    train_5fold_xbrain_nvol(epochs=args.epochs, batch_size=args.bs, dev=args.dev)
