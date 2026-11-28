"""Step 3: PhotoEEG-NVOL (V6) — B5->Plus16 (16-Spatial-Token, 60.5%!) + Super-L14/L18 (63.5%!)
+ Explicit 2D Edge32/RGB32 + 2-Pass Closed-Loop Dual-IP SDXL-Base Renderer!

Directly compares V6 against BOTH V5 references (R0_V5_1Draw & R1_V5_Sel6) on sub-08 & sub-10
across BOTH canonical first12 (#000-#011) and spaced12 (12 diverse categories).

Gate-2b Verified Signal Upgrades (100% Zero Evaluator Leakage — LAION CLIP-ViT-H/14 + F + Edge32/RGB32 ONLY!):
  - B5 -> Plus16 (16x2048): 53.85% 10-sub mean (60.5% s08, 56.5% s10) -> +15.7% ABOVE B5->H14 (38.15%)!
  - Super-L14 (0.65 XB + 0.35 B5->L14): 57.25% 10-sub mean (63.5% s08, 62.0% s10) -> +7.7% over B5!
  - Super-L18 (0.65 XB + 0.35 B5->L18): 53.50% 10-sub mean (61.0% s08, 58.5% s10) -> +10.0% over B5!
  - Edge32 (r = 0.413 mean10) + RGB32 (r = 0.341 mean10) explicit 2D contour & color!
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

RAD = Path(os.environ.get("RAD_ROOT", "/path/to/rad"))
for sub in ("code/exp_photo", "code/Brain-HIVE", "code/rad", "code/exp"):
    p = str(RAD / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from common import EMB_KEYS
from fenc import FEmbedder
from train_photoeeg_encoders import nz
from train_strong_h14_and_diag import calibrate_h14
from run_v4_photo_ultra import PhotoUltraSDXLBase
from run_v5_cascade_photo import build_b5_openvocab_prompts
from run_all10_photocascade import run_stage1_both, PureZeroLeakVerifier, save_panel, FIRST_12, SPACED_12
from eval_photo_suite import PhotoFidelityEvaluator

PREP = RAD / "data/prep"
TGT = RAD / "runs/photo_eeg/targets"
NVOL_DIR = RAD / "runs/photo_eeg/nvol_v6"
OUT_ROOT = RAD / "runs/photo_eeg/v6_renders"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def fit_train_only_bridges(dev: str = "cuda:0"):
    """Fit exact train-only Ridge bridges on 16,540 training images (zero test leakage!):
      - W_fh  : F -> H14 (1024 -> 1024)
      - W_fp, V_p : F -> Plus16 (1024 -> 16x2048 via PCA-768, 53.85% 10-sub mean / 60.5% s08!)
      - W_f14 : F -> NVOL-L14 (1024 -> 1280)
      - W_f18 : F -> NVOL-L18 (1024 -> 1280)
    """
    cache_p = NVOL_DIR / "train_only_bridges_v6.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.time()
    nvol_tr = torch.load(TGT / "nvol_h14_train.pt", map_location="cpu", weights_only=False)
    F_tr = torch.from_numpy(np.load(PREP / "F_train.npy")).float().to(dev)
    H_tr = nz(torch.from_numpy(np.load(TGT / "h14_fin_train.npy")).float()).to(dev)
    P_tr = torch.from_numpy(np.load(TGT / "plus16_train.npy").astype(np.float32)).to(dev)
    L14_tr = nz(0.5 * nvol_tr["cls"][14].float() + 0.5 * nvol_tr["avg"][14].float()).to(dev)
    L18_tr = nz(0.5 * nvol_tr["cls"][18].float() + 0.5 * nvol_tr["avg"][18].float()).to(dev)

    mu_F = F_tr.mean(0, keepdim=True)
    mu_H = H_tr.mean(0, keepdim=True)
    mu_P = P_tr.mean(0, keepdim=True)
    mu_14 = L14_tr.mean(0, keepdim=True)
    mu_18 = L18_tr.mean(0, keepdim=True)

    Fc = F_tr - mu_F
    G = Fc.T @ Fc
    eye = torch.eye(1024, device=dev)

    W_fh = torch.linalg.solve(G + 100.0 * eye, Fc.T @ (H_tr - mu_H))
    W_f14 = torch.linalg.solve(G + 100.0 * eye, Fc.T @ nz(L14_tr - mu_14))
    W_f18 = torch.linalg.solve(G + 100.0 * eye, Fc.T @ nz(L18_tr - mu_18))

    torch.manual_seed(20261128)
    Pc = (P_tr - mu_P).flatten(1)
    p16_c_norm = float(Pc.norm(dim=-1).mean().item())
    _, _, V_p = torch.pca_lowrank(Pc, q=768, center=False, niter=4)
    Zp = Pc @ V_p
    W_fp = torch.linalg.solve(G + 150.0 * eye, Fc.T @ Zp)

    emb_tr = torch.load(PREP / "emb_train.pt", map_location="cpu", weights_only=False)
    h14_k = [k for k in emb_tr.keys() if "H" in k or "h14" in k.lower()][0]
    h14_raw_norm = float(emb_tr[h14_k].float().norm(dim=-1).mean().item())
    del emb_tr

    out = {
        "mu_F": mu_F.cpu(), "mu_H": mu_H.cpu(), "mu_P": mu_P.cpu(),
        "mu_14": mu_14.cpu(), "mu_18": mu_18.cpu(),
        "W_fh": W_fh.cpu(), "W_f14": W_f14.cpu(), "W_f18": W_f18.cpu(),
        "W_fp": W_fp.cpu(), "V_p": V_p.cpu(),
        "p16_c_norm": p16_c_norm, "h14_raw_norm": h14_raw_norm,
    }
    torch.save(out, cache_p)
    print(f"[SAVED] train-only bridges {cache_p} ({time.time()-t0:.1f}s)", flush=True)
    return out


class CorticalHierarchyVerifierV6:
    """100% Zero-Leakage Cortical-Hierarchy Verifier:
      - FEmbedder (B5 F: 70%+): 0.36
      - Super-L14 (0.65 XB + 0.35 B5->L14: 63.5% on s08 / 62.0% on s10!): 0.22
      - Super-L18 (0.65 XB + 0.35 B5->L18: 61.0% on s08 / 58.5% on s10!): 0.14
      - sp2_L14/L22 (2x2 quadrant spatial NVOL): 0.08
      - LAION H14-L32: 0.06
      - Sobel Edge32 Pearson r (r=0.42 2D contour!): 0.07
      - RGB32 Pearson r (r=0.35 2D color!): 0.07
    ZERO DINOv2 / OpenAI CLIP-L/14 / Inception / EffNet / AlexNet / SSIM / PixCorr!
    """
    def __init__(self, vae, means: dict, dev: str = "cuda:0"):
        self.dev = dev
        self.vae = vae
        self.fe = FEmbedder(dev=dev)
        self.vis = self.fe.h14
        self.mean_img = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
        self.std_img = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
        self.means = {k: v.float().to(dev) for k, v in means.items()}
        self.kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev).view(1, 1, 3, 3) / 4.0
        self.ky = self.kx.transpose(2, 3)
        self._fcache = {}

    @torch.inference_mode()
    def extract_features(self, imgs_u8: torch.Tensor):
        key = id(imgs_u8)
        if key in self._fcache:
            return self._fcache[key]
        N = imgs_u8.shape[0]
        f_out = torch.empty((N, 1024), device=self.dev)
        h32_out = torch.empty((N, 1024), device=self.dev)
        l14_out = torch.empty((N, 1280), device=self.dev)
        l18_out = torch.empty((N, 1280), device=self.dev)
        sp14_out = torch.empty((N, 4, 1280), device=self.dev)
        sp22_out = torch.empty((N, 4, 1280), device=self.dev)
        edge_out = torch.empty((N, 1024), device=self.dev)
        rgb_out = torch.empty((N, 3072), device=self.dev)
        lat_out = torch.empty((N, 1024), device=self.dev)

        for j in range(0, N, 5):
            sl = slice(j, min(N, j + 5))
            xb = imgs_u8[sl].to(self.dev, dtype=torch.float32) / 255.0
            parts = self.fe.parts(xb)
            f_out[sl] = self.fe.fuse(**parts).float()
            h32_out[sl] = nz(parts[EMB_KEYS[0]].float(), dim=-1)

            z_enc = self.vae.encode(xb * 2.0 - 1.0).latent_dist.mean * self.vae.config.scaling_factor
            z_lo = F.avg_pool2d(z_enc.float(), 4).flatten(1)
            lat_out[sl] = nz(z_lo - z_lo.mean(1, keepdim=True), dim=-1)

            x224 = F.interpolate(xb, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
            rgb_out[sl] = F.interpolate(x224, size=(32, 32), mode="area").flatten(1)
            gray = 0.299 * x224[:, 0:1] + 0.587 * x224[:, 1:2] + 0.114 * x224[:, 2:3]
            gx = F.conv2d(gray, self.kx, padding=1)
            gy = F.conv2d(gray, self.ky, padding=1)
            mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            edge_out[sl] = F.interpolate(mag, size=(32, 32), mode="area").flatten(1)

            xn = ((x224 - self.mean_img) / self.std_img).half()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = self.vis(pixel_values=xn, output_hidden_states=True)
            hs = out.hidden_states
            for L, dst in ((14, l14_out), (18, l18_out)):
                hL = hs[L].float()
                dst[sl] = nz(0.5 * nz(hL[:, 0, :]) + 0.5 * nz(hL[:, 1:, :].mean(1)))
            for L, dst in ((14, sp14_out), (22, sp22_out)):
                hL = hs[L][:, 1:, :].float().transpose(1, 2).reshape(-1, 1280, 16, 16)
                g2 = F.avg_pool2d(hL, 8).permute(0, 2, 3, 1).reshape(-1, 4, 1280)
                dst[sl] = nz(g2, dim=-1)

        res = {
            "f": f_out, "h32": h32_out, "l14": l14_out, "l18": l18_out,
            "sp14": sp14_out, "sp22": sp22_out, "edge": edge_out, "rgb": rgb_out, "lat": lat_out,
        }
        self._fcache[key] = res
        return res

    @torch.inference_mode()
    def select_best(self, cand_list: list, tgts: dict, mode: str = "nvol_hier"):
        K = len(cand_list)
        N = cand_list[0].shape[0]

        tf = nz(tgts["f"].to(self.dev) - self.means["f"])
        th = nz(tgts["h32"].to(self.dev) - self.means["h32"])
        t14 = nz(tgts["super_l14"].to(self.dev))
        t18 = nz(tgts["super_l18"].to(self.dev))
        tsp14 = nz(tgts["sp14"].to(self.dev), dim=-1)
        tsp22 = nz(tgts["sp22"].to(self.dev), dim=-1)
        te = tgts["edge32"].to(self.dev).flatten(1)
        te = nz(te - te.mean(1, keepdim=True))
        tr = tgts["rgb32"].to(self.dev).flatten(1)
        tr = nz(tr - tr.mean(1, keepdim=True))
        tz = F.avg_pool2d(tgts["z0"].to(self.dev).float(), 4).flatten(1)
        tz = nz(tz - tz.mean(1, keepdim=True))

        sf = torch.zeros((K, N), device=self.dev)
        sh = torch.zeros((K, N), device=self.dev)
        s14 = torch.zeros((K, N), device=self.dev)
        s18 = torch.zeros((K, N), device=self.dev)
        ssp = torch.zeros((K, N), device=self.dev)
        se = torch.zeros((K, N), device=self.dev)
        sr = torch.zeros((K, N), device=self.dev)
        slat = torch.zeros((K, N), device=self.dev)

        feats_list = []
        torch.cuda.empty_cache()
        for k, imgs_u8 in enumerate(cand_list):
            ft = self.extract_features(imgs_u8)
            feats_list.append(ft)
            sf[k] = (nz(ft["f"] - self.means["f"]) * tf).sum(-1)
            sh[k] = (nz(ft["h32"] - self.means["h32"]) * th).sum(-1)
            s14[k] = (nz(ft["l14"] - self.means["l14"]) * t14).sum(-1)
            s18[k] = (nz(ft["l18"] - self.means["l18"]) * t18).sum(-1)
            c14 = (nz(ft["sp14"] - self.means["sp14"], dim=-1) * tsp14).sum(-1).mean(-1)
            c22 = (nz(ft["sp22"] - self.means["sp22"], dim=-1) * tsp22).sum(-1).mean(-1)
            ssp[k] = 0.5 * (c14 + c22)
            fe_c = nz(ft["edge"] - ft["edge"].mean(1, keepdim=True))
            fr_c = nz(ft["rgb"] - ft["rgb"].mean(1, keepdim=True))
            se[k] = (fe_c * te).sum(-1)
            sr[k] = (fr_c * tr).sum(-1)
            slat[k] = (ft["lat"] * tz).sum(-1)

        def zp(m):
            return (m - m.mean(dim=0, keepdim=True)) / (m.std(dim=0, keepdim=True) + 1e-6)

        if mode == "v5_orig":
            tot = 0.70 * zp(sf) + 0.15 * zp(sh) + 0.15 * zp(slat)
        elif mode == "nvol_hier":
            tot = (0.34 * zp(sf) + 0.22 * zp(s14) + 0.14 * zp(s18) + 0.08 * zp(ssp)
                   + 0.06 * zp(sh) + 0.06 * zp(se) + 0.05 * zp(sr) + 0.05 * zp(slat))
        elif mode == "nvol_heavy":
            tot = (0.28 * zp(sf) + 0.28 * zp(s14) + 0.18 * zp(s18) + 0.10 * zp(ssp)
                   + 0.08 * zp(se) + 0.08 * zp(sr))
        else:
            raise ValueError(mode)

        best_k = tot.argmax(dim=0).cpu()
        out = torch.empty_like(cand_list[0])
        best_h32 = torch.empty((N, 1024), device=self.dev)
        hist = [int((best_k == k).sum().item()) for k in range(K)]
        for i in range(N):
            ki = int(best_k[i])
            out[i] = cand_list[ki][i]
            best_h32[i] = feats_list[ki]["h32"][i]
        return out, hist, best_h32.cpu()


def run_v6_dev(subs=(8, 10), dev: str = "cuda:0", num_steps: int = 18, batch_size: int = 8):
    pack = torch.load(NVOL_DIR / "xbrain_nvol_all10_preds.pt", map_location="cpu", weights_only=False)
    br = fit_train_only_bridges(dev=dev)
    means = {k: v.float() for k, v in pack["means"].items()}
    mu_F, mu_H, mu_P = br["mu_F"], br["mu_H"], br["mu_P"]
    W_fh, W_f14, W_f18 = br["W_fh"], br["W_f14"], br["W_f18"]
    W_fp, V_p = br["W_fp"], br["V_p"]
    p16_c_norm = br["p16_c_norm"]
    h14_raw_norm = br["h14_raw_norm"]

    # Pass 1: Generate Stage-1 Turbo blueprint ONCE per subject on full B5 F (63.5%/70.8%), then free Turbo!
    s1_cache = {}
    for s in subs:
        c_b5 = torch.from_numpy(np.load(RAD / f"runs/cond/cone_b5_w1.00/sub-{s:02d}.npy")).float()
        z0_ridge = torch.from_numpy(np.load(RAD / f"runs/low/sub-{s:02d}/lat512_b5_v2_n0.80.npy")).float()
        p_s1 = OUT_ROOT / f"s1_b5_sub-{s:02d}.pt"
        if p_s1.exists():
            d1 = torch.load(p_s1, map_location="cpu", weights_only=False)
        else:
            _, im_b1, h14_b1 = run_stage1_both(c_b5, z0_ridge, mu_F, sub_id=s, dev=dev)
            d1 = {"im_b1": im_b1, "h14_b1": h14_b1}
            torch.save(d1, p_s1)
        s1_cache[s] = d1

    # Pass 2: Load SDXL-Base + CorticalHierarchyVerifierV6 + Blind Evaluator
    gen = PhotoUltraSDXLBase(dev=dev)
    ver = CorticalHierarchyVerifierV6(gen.vae, means, dev=dev)
    ev = PhotoFidelityEvaluator(dev)
    dummy_p16 = torch.zeros((200, 16, 2048), dtype=torch.float32)

    for s in subs:
        ver._fcache.clear()
        s_idx = s - 1
        d1 = s1_cache[s]
        c_b5 = torch.from_numpy(np.load(RAD / f"runs/cond/cone_b5_w1.00/sub-{s:02d}.npy")).float()
        z0_ridge = torch.from_numpy(np.load(RAD / f"runs/low/sub-{s:02d}/lat512_b5_v2_n0.80.npy")).float()
        rgb32_pred = pack["test_ens"]["rgb32"][s_idx].float()
        edge32_pred = pack["test_ens"]["edge32"][s_idx].float()

        @torch.inference_mode()
        def enc_u8(u8_t):
            z = torch.empty((len(u8_t), 4, 64, 64), dtype=torch.float32)
            for j in range(0, len(u8_t), 5):
                sl = slice(j, min(len(u8_t), j + 5))
                xb = (u8_t[sl].to(dev).float() / 255.0) * 2.0 - 1.0
                z[sl] = (gen.vae.encode(xb).latent_dist.mean * gen.vae.config.scaling_factor).cpu()
            return z

        z_draft = enc_u8(d1["im_b1"])
        rgb512 = F.interpolate(rgb32_pred, size=(512, 512), mode="bicubic", align_corners=False).clamp(0, 1)
        z_rgb = enc_u8((rgb512 * 255.0).round().byte())
        z0_sharp = 0.72 * z0_ridge + 0.28 * z_rgb

        # 1. Verified Gate-2b B5->Plus16 (60.5% on s08 / 56.5% on s10!! +15.7% over B5->H14!)
        dp_b5_raw = ((c_b5 - mu_F) @ W_fp) @ V_p.T  # [200, 32768]
        # Scale centered Plus16 to empirical natural-image centered RMS (spread=1.05..1.25 -> crisp, zero off-manifold blowup!)
        p16_b5_110 = mu_P + (nz(dp_b5_raw) * (p16_c_norm * 1.10)).view(200, 16, 2048)
        p16_b5_125 = mu_P + (nz(dp_b5_raw) * (p16_c_norm * 1.25)).view(200, 16, 2048)

        # Blend B5->Plus16 (0.85) + XBrain-NVOL Plus16 (0.15)
        dp_xb = pack["test_ens"]["p16"][s_idx].float().flatten(1)
        dp_mix = nz(0.85 * nz(dp_b5_raw) + 0.15 * nz(dp_xb))
        p16_mix_115 = mu_P + (dp_mix * (p16_c_norm * 1.15)).view(200, 16, 2048)

        # 2. High-SNR H14 (B5->H14 + 25% Stage-1 F-native draft H14)
        h_b5 = nz(mu_H + (c_b5 - mu_F) @ W_fh)
        h_casc = nz(0.75 * h_b5 + 0.25 * nz(d1["h14_b1"].float()))
        h_c16 = calibrate_h14(h_casc, mu_H, h14_raw_norm, angle_gain=1.60)
        h_c185 = calibrate_h14(h_casc, mu_H, h14_raw_norm, angle_gain=1.85)
        h_dir17 = calibrate_h14(h_b5, mu_H, h14_raw_norm, angle_gain=1.70)

        # 3. Verified Gate-2b Super-L14 (63.5% s08 / 62.0% s10!) & Super-L18 (61.0% s08 / 58.5% s10!)
        super_l14 = nz(0.65 * nz(pack["test_ens"]["l14"][s_idx].float()) + 0.35 * nz((c_b5 - mu_F) @ W_f14))
        super_l18 = nz(0.65 * nz(pack["test_ens"]["l18"][s_idx].float()) + 0.35 * nz((c_b5 - mu_F) @ W_f18))

        p_gen = ["a sharp realistic natural photograph, crisp object detail, natural lighting"] * 200
        p_ov, _, _ = build_b5_openvocab_prompts(h_casc, mu_H, margin_thresh=0.015)

        tgts_sub = {
            "f": c_b5, "h32": h_casc,
            "super_l14": super_l14, "super_l18": super_l18,
            "sp14": pack["test_ens"]["sp14"][s_idx].float(),
            "sp22": pack["test_ens"]["sp22"][s_idx].float(),
            "edge32": edge32_pred, "rgb32": rgb32_pred, "z0": z0_ridge,
        }

        print(f"\n================ V6 RENDER SHOWDOWN: sub-{s:02d} ================", flush=True)
        arms = {}
        def record(name, imgs, extra=""):
            torch.cuda.empty_cache()
            m = ev.evaluate(imgs, compute_lowlevel=True)
            arms[name] = (imgs, m)
            print(
                f"  [V6 s{s:02d} {name:28s}] | "
                f"DINO={m['dino_t1']:5.2f}% T5={m['dino_t5']:5.2f}% 2w={m['dino_2way']:4.1f}% cos={m['dino_cos']:.3f} p8={m['dino_patch_cos']:.3f} | "
                f"CLIP={m['clip_img200_t1']:5.2f}% ZS200={m['zs_obj200_t1']:5.2f}% ZS1823={m['zs_obj1823_t1']:4.2f}% | "
                f"A2/5={m['alex2']:4.1f}/{m['alex5']:4.1f} Inc={m['incep_2way']:4.1f} 2wC={m['clip_2way']:4.1f} "
                f"Eff={m['eff_dist']:.3f} Pix={m['pixcorr']:.3f} SSIM={m['ssim']:.3f}{extra}",
                flush=True,
            )

        # --- Exact V5 Baseline Draws (for strictly paired V5 vs V6 comparison!) ---
        im_v5_1 = gen.generate(h_c16, dummy_p16, z0_lat=z_draft, prompts=p_gen,
                               scale_std=0.88, scale_plus=0.0, cfg_scale=5.3, num_steps=num_steps, strength=0.58,
                               early_anchor_steps=0, sub_id=s, draw_k=10, batch_size=batch_size)
        im_v5_2 = gen.generate(h_c16, dummy_p16, z0_lat=z_draft, prompts=p_ov,
                               scale_std=0.80, scale_plus=0.0, cfg_scale=5.4, num_steps=num_steps, strength=0.58,
                               early_anchor_steps=0, sub_id=s, draw_k=11, batch_size=batch_size)
        im_v5_3 = gen.generate(h_c16, dummy_p16, z0_lat=z_draft, prompts=p_gen,
                               scale_std=0.86, scale_plus=0.0, cfg_scale=5.5, num_steps=num_steps, strength=0.52,
                               early_anchor_steps=0, sub_id=s, draw_k=12, batch_size=batch_size)
        im_v5_4 = gen.generate(h_c185, dummy_p16, z0_lat=z_draft, prompts=p_gen,
                               scale_std=0.88, scale_plus=0.0, cfg_scale=5.3, num_steps=num_steps, strength=0.56,
                               early_anchor_steps=0, sub_id=s, draw_k=13, batch_size=batch_size)
        im_v5_5 = gen.generate(h_c16, dummy_p16, z0_lat=z_draft, prompts=p_gen,
                               scale_std=0.88, scale_plus=0.0, cfg_scale=5.2, num_steps=num_steps, strength=0.64,
                               early_anchor_steps=0, sub_id=s, draw_k=14, batch_size=batch_size)
        im_v5_6 = gen.generate(h_c185, dummy_p16, z0_lat=z_draft, prompts=p_ov,
                               scale_std=0.80, scale_plus=0.0, cfg_scale=5.4, num_steps=num_steps, strength=0.62,
                               early_anchor_steps=0, sub_id=s, draw_k=15, batch_size=batch_size)
        v5_pool = [im_v5_1, im_v5_2, im_v5_3, im_v5_4, im_v5_5, im_v5_6]
        record("R0_V5_Cascade_1Draw", im_v5_1)
        im_v5_sel6, h_v5, _ = ver.select_best(v5_pool, tgts_sub, mode="v5_orig")
        record("R1_V5_Cascade_Sel6", im_v5_sel6, extra=f" hist={h_v5}")

        # --- ISOLATION TEST A: Does Cortical-Hierarchy Verifier (Super-L14 63.5% + Super-L18 61% + Edge32/RGB32)
        #     beat V5 Verifier ON THE EXACT SAME 6 V5 CANDIDATES?! ---
        im_v5_nvolver, h_nv, _ = ver.select_best(v5_pool, tgts_sub, mode="nvol_hier")
        record("A1_SamePool_NVOLHierVer", im_v5_nvolver, extra=f" hist={h_nv}")

        # --- NEW V6 B5->Plus16 (16-Spatial-Token, 60.5%!) PHOTOREALISTIC CANDIDATES! ---
        # M1: Cascade + Dual IP (Std-H14 0.45 + B5->Plus16 0.55)
        im_m1 = gen.generate(h_c16, p16_b5_110, z0_lat=z_draft, prompts=p_gen,
                             scale_std=0.45, scale_plus=0.55, cfg_scale=5.3, num_steps=num_steps, strength=0.58,
                             early_anchor_steps=0, sub_id=s, draw_k=30, batch_size=batch_size)
        record("M1_Casc_Dual_B5Plus16", im_m1)

        # M2: Cascade + Pure B5->Plus16 (scale_std=0.0, scale_plus=0.90!) — tests pure 60.5% 16-spatial-token adapter!
        im_m2 = gen.generate(h_c16, p16_b5_110, z0_lat=z_draft, prompts=p_gen,
                             scale_std=0.0, scale_plus=0.90, cfg_scale=5.2, num_steps=num_steps, strength=0.60,
                             early_anchor_steps=0, sub_id=s, draw_k=31, batch_size=batch_size)
        record("M2_Casc_Pure_B5Plus16", im_m2)

        # M3: Cascade + Dual MixPlus16 (B5->P16 + XB_P16) + High-Spread 1.25 + str=0.64 (more creative shape fix!)
        im_m3 = gen.generate(h_c185, p16_b5_125, z0_lat=z_draft, prompts=p_gen,
                             scale_std=0.35, scale_plus=0.65, cfg_scale=5.4, num_steps=num_steps, strength=0.64,
                             early_anchor_steps=0, sub_id=s, draw_k=32, batch_size=batch_size)
        record("M3_Casc_HiPlus16_Str64", im_m3)

        # M4: Direct SDXL-Base + B5->Plus16 (100% FREE OF TURBO MISTAKES!! z0_sharp + Early4!)
        im_m4 = gen.generate(h_dir17, p16_mix_115, z0_lat=z0_sharp, prompts=p_gen,
                             scale_std=0.35, scale_plus=0.68, cfg_scale=5.0, num_steps=num_steps, strength=0.74,
                             early_anchor_steps=4, early_anchor_gain=0.15, early_anchor_lp=10, sub_id=s, draw_k=33, batch_size=batch_size)
        record("M4_DirectBase_B5Plus16", im_m4)

        # M5: Cascade + Dual B5->Plus16 + Confidence-Gated OpenVocab Prompt!
        im_m5 = gen.generate(h_c16, p16_mix_115, z0_lat=z_draft, prompts=p_ov,
                             scale_std=0.40, scale_plus=0.50, cfg_scale=5.4, num_steps=num_steps, strength=0.58,
                             early_anchor_steps=0, sub_id=s, draw_k=34, batch_size=batch_size)
        record("M5_Casc_DualPlus16_OV", im_m5)

        # M6: Pass-1 -> Pass-2 Closed-Loop NVOL Refinement (pushes H14 along exact missed semantic residual!)
        _, _, best_h_img = ver.select_best([im_m1, im_m2, im_m3, im_m4, im_m5], tgts_sub, mode="nvol_hier")
        dh_tgt = nz(h_b5 - mu_H)
        dh_img = nz(best_h_img - mu_H)
        dh_miss = dh_tgt - (dh_tgt * dh_img).sum(-1, keepdim=True) * dh_img
        h_loop_18 = calibrate_h14(nz(h_casc + 0.45 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.80)
        im_m6 = gen.generate(h_loop_18, p16_b5_110, z0_lat=z_draft, prompts=p_gen,
                             scale_std=0.50, scale_plus=0.50, cfg_scale=5.4, num_steps=num_steps, strength=0.56,
                             early_anchor_steps=0, sub_id=s, draw_k=35, batch_size=batch_size)
        record("M6_ClosedLoop_DualPlus16", im_m6)

        # --- FINAL V6 VERIFIER COMBINATIONS ---
        # V6_S6_Plus16Only: 6 new Plus16/Dual draws ranked by Cortical-Hierarchy Verifier (strictly compute-matched Sel6!)
        v6_6 = [im_m1, im_m2, im_m3, im_m4, im_m5, im_m6]
        im_s6, h_s6, _ = ver.select_best(v6_6, tgts_sub, mode="nvol_hier")
        record("V6_Plus16_HierSel6", im_s6, extra=f" hist={h_s6}")

        # V6_S6_Hybrid: Best 6 diverse draws (3 DualPlus16 + 1 DirectPlus16 + 2 Std-Cascade) — compute-matched Sel6!
        hyb_6 = [im_v5_1, im_v5_3, im_m1, im_m2, im_m4, im_m6]
        im_hyb6, h_hyb6, _ = ver.select_best(hyb_6, tgts_sub, mode="nvol_hier")
        record("V6_Hybrid_HierSel6", im_hyb6, extra=f" hist={h_hyb6}")

        # V6_S12_Full: Full 12-draw pool (6 Std + 6 Plus16/Direct/ClosedLoop) ranked by Cortical-Hierarchy Verifier!
        full_12 = v5_pool + v6_6
        im_s12, h_s12, _ = ver.select_best(full_12, tgts_sub, mode="nvol_hier")
        record("V6_Full_HierSel12", im_s12, extra=f" hist={h_s12}")

        cols = [
            ("V5 Sel6 (Prev)", arms["R1_V5_Cascade_Sel6"][0]),
            ("V6 DualP16 (M1)", arms["M1_Casc_Dual_B5Plus16"][0]),
            ("V6 PureP16 (M2)", arms["M2_Casc_Pure_B5Plus16"][0]),
            ("V6 DirectP16 (M4)", arms["M4_DirectBase_B5Plus16"][0]),
            ("V6 Plus16 Sel6", arms["V6_Plus16_HierSel6"][0]),
            ("V6 Hybrid Sel6", arms["V6_Hybrid_HierSel6"][0]),
            ("V6 Full Sel12", arms["V6_Full_HierSel12"][0]),
        ]
        save_panel(ev.gt_512, cols, ev.test_names, OUT_ROOT / f"gallery_v6_sub-{s:02d}_first12.jpg", FIRST_12)
        save_panel(ev.gt_512, cols, ev.test_names, OUT_ROOT / f"gallery_v6_sub-{s:02d}_spaced12.jpg", SPACED_12)
        json.dump({k: v[1] for k, v in arms.items()}, open(OUT_ROOT / f"metrics_v6_sub-{s:02d}.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", type=str, default="8,10")
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    subs = [int(x) for x in args.subs.split(",") if x.strip()]
    run_v6_dev(subs=subs, dev="cuda:0", num_steps=args.steps, batch_size=args.bs)
