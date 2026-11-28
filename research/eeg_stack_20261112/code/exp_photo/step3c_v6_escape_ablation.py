"""Step 3c: 4-Minute Head-to-Head Ablation on sub-08 & sub-10:
  1. Clean Anti-Chimera Photographic Negative Prompt
  2. Pool A (LoopPlus-Clean6, strictly 6 draws) vs Pool B (LoopPlus-Escape6 with Turbo-Free Direct z0_ridge Escape draw, strictly 6 draws!)
  3. Three Zero-Leakage Verifiers on the EXACT SAME 6 draws: NVOLVer, BlendVer (balanced), FVer!
100% Zero Evaluator Leakage (LAION CLIP-ViT-H/14 + FEmbedder + IPAdapterPlus Resampler + Sobel Edge32 + RGB32 ONLY).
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

from train_photoeeg_encoders import nz
from train_strong_h14_and_diag import calibrate_h14
from run_v4_photo_ultra import PhotoUltraSDXLBase
from run_v5_cascade_photo import build_b5_openvocab_prompts
from run_all10_photocascade import run_stage1_both, save_panel, FIRST_12, SPACED_12
from step3_v6_nvol_photo_renderer import fit_train_only_bridges, CorticalHierarchyVerifierV6
from step3b_v6_loopplus_clean import extract_plus16_from_u8
from eval_photo_suite import PhotoFidelityEvaluator

NVOL_DIR = RAD / "runs/photo_eeg/nvol_v6"
V6_ROOT = RAD / "runs/photo_eeg/v6_renders"
OUT_ROOT = RAD / "runs/photo_eeg/v6_escape_dev"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

NEG_CLEAN = (
    "clay, plastic, 3d render, blurry, low contrast, muddy, monochrome, abstract, "
    "distorted, deformed, surreal, double exposure, collage, mutated, creepy, ugly, "
    "watermark, text, artifact"
)


class MultiModeVerifierV6(CorticalHierarchyVerifierV6):
    """Extends CorticalHierarchyVerifierV6 with BlendVer (0.50*F + 0.16*L14 + 0.10*L18 + 0.10*H14 + 0.04*sp + 0.05*Edge + 0.05*VAE)."""
    @torch.inference_mode()
    def select_best(self, cand_list: list, tgts: dict, mode: str = "blend_v6"):
        if mode in ("v5_orig", "nvol_hier", "nvol_heavy"):
            return super().select_best(cand_list, tgts, mode=mode)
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

        if mode == "blend_v6":
            tot = (0.50 * zp(sf) + 0.16 * zp(s14) + 0.10 * zp(s18) + 0.10 * zp(sh)
                   + 0.04 * zp(ssp) + 0.04 * zp(se) + 0.06 * zp(slat))
        elif mode == "blend_v6_o8":
            # Strictly single-subject O8 mode: zero cross-subject XBrain features!
            # Uses ONLY O8 F (0.52) + O8->L14 (0.16) + O8->L18 (0.10) + O8->H14 (0.12) + O8 VAE_Lat16 (0.10)
            tot = 0.52 * zp(sf) + 0.16 * zp(s14) + 0.10 * zp(s18) + 0.12 * zp(sh) + 0.10 * zp(slat)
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


def run_ablation(sub: int, dev: str = "cuda:0", num_steps: int = 18, batch_size: int = 8):
    t0 = time.time()
    pack = torch.load(NVOL_DIR / "xbrain_nvol_all10_preds.pt", map_location="cpu", weights_only=False)
    br = fit_train_only_bridges(dev=dev)
    means = {k: v.float() for k, v in pack["means"].items()}
    mu_F, mu_H, mu_P = br["mu_F"], br["mu_H"], br["mu_P"]
    W_fh, W_f14, W_f18 = br["W_fh"], br["W_f14"], br["W_f18"]
    W_fp, V_p = br["W_fp"], br["V_p"]
    p16_c_norm = br["p16_c_norm"]
    h14_raw_norm = br["h14_raw_norm"]

    from diffusers import StableDiffusionXLPipeline
    p_tmp = StableDiffusionXLPipeline.from_pretrained(str(RAD / "models/sdxl-turbo"), torch_dtype=torch.float16, variant="fp16")
    p_tmp.load_ip_adapter(str(RAD / "models/IP-Adapter"), subfolder="sdxl_models",
                          weight_name="ip-adapter-plus_sdxl_vit-h.safetensors", image_encoder_folder=None)
    resampler = p_tmp.unet.encoder_hid_proj.image_projection_layers[0].to(dev, dtype=torch.float16).eval()
    del p_tmp
    torch.cuda.empty_cache()

    p_s1 = V6_ROOT / f"s1_b5_sub-{sub:02d}.pt"
    d1 = torch.load(p_s1, map_location="cpu", weights_only=False)
    c_b5 = torch.from_numpy(np.load(RAD / f"runs/cond/cone_b5_w1.00/sub-{sub:02d}.npy")).float()
    z0_ridge = torch.from_numpy(np.load(RAD / f"runs/low/sub-{sub:02d}/lat512_b5_v2_n0.80.npy")).float()

    gen = PhotoUltraSDXLBase(dev=dev)
    ver = MultiModeVerifierV6(gen.vae, means, dev=dev)
    ev = PhotoFidelityEvaluator(dev)

    s_idx = sub - 1
    @torch.inference_mode()
    def enc_u8(u8_t):
        z = torch.empty((len(u8_t), 4, 64, 64), dtype=torch.float32)
        for j in range(0, len(u8_t), 5):
            sl = slice(j, min(len(u8_t), j + 5))
            xb = (u8_t[sl].to(dev).float() / 255.0) * 2.0 - 1.0
            z[sl] = (gen.vae.encode(xb).latent_dist.mean * gen.vae.config.scaling_factor).cpu()
        return z

    z_draft = enc_u8(d1["im_b1"])
    h_b5 = nz(mu_H + (c_b5 - mu_F) @ W_fh)
    h_casc = nz(0.75 * h_b5 + 0.25 * nz(d1["h14_b1"].float()))
    h_c16 = calibrate_h14(h_casc, mu_H, h14_raw_norm, angle_gain=1.60)
    h_dir18 = calibrate_h14(h_b5, mu_H, h14_raw_norm, angle_gain=1.80)

    dp_b5_dir = nz(((c_b5 - mu_F) @ W_fp) @ V_p.T)
    p16_b5_108 = mu_P + (dp_b5_dir * (p16_c_norm * 1.08)).view(200, 16, 2048)

    super_l14 = nz(0.65 * nz(pack["test_ens"]["l14"][s_idx].float()) + 0.35 * nz((c_b5 - mu_F) @ W_f14))
    super_l18 = nz(0.65 * nz(pack["test_ens"]["l18"][s_idx].float()) + 0.35 * nz((c_b5 - mu_F) @ W_f18))
    p_gen = ["a sharp realistic natural photograph, crisp object detail, natural lighting"] * 200
    p_ov, _, _ = build_b5_openvocab_prompts(h_casc, mu_H, margin_thresh=0.015)

    tgts_sub = {
        "f": c_b5, "h32": h_casc,
        "super_l14": super_l14, "super_l18": super_l18,
        "sp14": pack["test_ens"]["sp14"][s_idx].float(),
        "sp22": pack["test_ens"]["sp22"][s_idx].float(),
        "edge32": pack["test_ens"]["edge32"][s_idx].float(),
        "rgb32": pack["test_ens"]["rgb32"][s_idx].float(),
        "z0": z0_ridge,
    }

    arms = {}
    def record(name, imgs, extra=""):
        torch.cuda.empty_cache()
        m = ev.evaluate(imgs, compute_lowlevel=True)
        arms[name] = (imgs, m)
        print(
            f"  [ESC s{sub:02d} {name:28s}] | "
            f"DINO={m['dino_t1']:5.2f}% T5={m['dino_t5']:5.2f}% cos={m['dino_cos']:.3f} p8={m['dino_patch_cos']:.3f} | "
            f"CLIP={m['clip_img200_t1']:5.2f}% ZS200={m['zs_obj200_t1']:5.2f}% ZS1823={m['zs_obj1823_t1']:4.2f}% | "
            f"A2/5={m['alex2']:4.1f}/{m['alex5']:4.1f} Inc={m['incep_2way']:4.1f} 2wC={m['clip_2way']:4.1f} "
            f"Eff={m['eff_dist']:.3f} Pix={m['pixcorr']:.3f} SSIM={m['ssim']:.3f}{extra}",
            flush=True,
        )

    # Pass 1 (2 draws)
    im_d1 = gen.generate(h_c16, p16_b5_108, z0_lat=z_draft, prompts=p_gen, neg_prompt=NEG_CLEAN,
                         scale_std=0.55, scale_plus=0.45, cfg_scale=5.3, num_steps=num_steps, strength=0.56,
                         early_anchor_steps=0, sub_id=sub, draw_k=40, batch_size=batch_size)
    im_d2 = gen.generate(h_c16, p16_b5_108, z0_lat=z_draft, prompts=p_ov, neg_prompt=NEG_CLEAN,
                         scale_std=0.52, scale_plus=0.42, cfg_scale=5.4, num_steps=num_steps, strength=0.58,
                         early_anchor_steps=0, sub_id=sub, draw_k=41, batch_size=batch_size)

    im_p1_best, _, best_h_img = ver.select_best([im_d1, im_d2], tgts_sub, mode="blend_v6")
    best_p16_img = extract_plus16_from_u8(im_p1_best, ver.vis, resampler, dev=dev)

    dh_tgt = nz(h_b5 - mu_H)
    dh_img = nz(best_h_img - mu_H)
    dh_miss = dh_tgt - (dh_tgt * dh_img).sum(-1, keepdim=True) * dh_img
    h_loop_18 = calibrate_h14(nz(h_casc + 0.45 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.80)
    h_loop_20 = calibrate_h14(nz(h_casc + 0.55 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.95)
    h_dir_loop = calibrate_h14(nz(h_b5 + 0.45 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.85)

    dp_img = nz((best_p16_img - mu_P).flatten(1))
    dp_miss = dp_b5_dir - (dp_b5_dir * dp_img).sum(-1, keepdim=True) * dp_img
    p16_loop_110 = mu_P + (nz(dp_b5_dir + 0.35 * dp_miss) * (p16_c_norm * 1.10)).view(200, 16, 2048)

    # Pass 2 Core Draws (Clean6 shared base)
    im_l1 = gen.generate(h_loop_18, p16_b5_108, z0_lat=z_draft, prompts=p_gen, neg_prompt=NEG_CLEAN,
                         scale_std=0.55, scale_plus=0.45, cfg_scale=5.4, num_steps=num_steps, strength=0.56,
                         early_anchor_steps=0, sub_id=sub, draw_k=42, batch_size=batch_size)
    im_l2 = gen.generate(h_loop_18, p16_loop_110, z0_lat=z_draft, prompts=p_gen, neg_prompt=NEG_CLEAN,
                         scale_std=0.52, scale_plus=0.48, cfg_scale=5.4, num_steps=num_steps, strength=0.58,
                         early_anchor_steps=0, sub_id=sub, draw_k=43, batch_size=batch_size)
    im_l3 = gen.generate(h_loop_20, p16_loop_110, z0_lat=z_draft, prompts=p_gen, neg_prompt=NEG_CLEAN,
                         scale_std=0.60, scale_plus=0.40, cfg_scale=5.5, num_steps=num_steps, strength=0.52,
                         early_anchor_steps=0, sub_id=sub, draw_k=44, batch_size=batch_size)
    im_l4 = gen.generate(h_loop_18, p16_loop_110, z0_lat=z_draft, prompts=p_ov, neg_prompt=NEG_CLEAN,
                         scale_std=0.50, scale_plus=0.42, cfg_scale=5.4, num_steps=num_steps, strength=0.62,
                         early_anchor_steps=0, sub_id=sub, draw_k=45, batch_size=batch_size)

    # Escape Draws (100% safe scale_plus <= 0.44!):
    # E1: Turbo-Free Direct z0_ridge Escape + LoopBoth (ZERO Turbo chimera lock-in!)
    im_e1 = gen.generate(h_dir_loop, p16_loop_110, z0_lat=z0_ridge, prompts=p_gen, neg_prompt=NEG_CLEAN,
                         scale_std=0.56, scale_plus=0.44, cfg_scale=5.2, num_steps=num_steps, strength=0.76,
                         early_anchor_steps=3, early_anchor_gain=0.14, early_anchor_lp=10,
                         sub_id=sub, draw_k=46, batch_size=batch_size)
    record("E1_DirectRidge_Esc_1Draw", im_e1)

    # E2: High-Freedom Cascade Escape (str=0.70, OV + LoopBoth)
    im_e2 = gen.generate(h_loop_18, p16_loop_110, z0_lat=z_draft, prompts=p_ov, neg_prompt=NEG_CLEAN,
                         scale_std=0.52, scale_plus=0.42, cfg_scale=5.4, num_steps=num_steps, strength=0.70,
                         early_anchor_steps=0, sub_id=sub, draw_k=47, batch_size=batch_size)
    record("E2_FreeCasc70_OV_1Draw", im_e2)

    # Compare Pool A (Clean6) vs Pool B (Escape6 = {D1, D2, L2, L3, E1, E2}) across ALL 3 Verifiers!
    pool_clean = [im_d1, im_d2, im_l1, im_l2, im_l3, im_l4]
    pool_esc = [im_d1, im_d2, im_l2, im_l3, im_e1, im_e2]

    for tag, pool in (("Clean6", pool_clean), ("Escape6", pool_esc)):
        for vname, mode in (("NVOLVer", "nvol_hier"), ("BlendVer", "blend_v6"), ("FVer", "v5_orig")):
            im_s, hist, _ = ver.select_best(pool, tgts_sub, mode=mode)
            record(f"{tag}_{vname}", im_s, extra=f" hist={hist}")

    cols = [
        ("Stage1 TurboF", d1["im_b1"]),
        ("E1 DirectRidge Esc", im_e1),
        ("E2 FreeCasc70 Esc", im_e2),
        ("Clean6 BlendVer", arms["Clean6_BlendVer"][0]),
        ("Escape6 BlendVer", arms["Escape6_BlendVer"][0]),
        ("Escape6 NVOLVer", arms["Escape6_NVOLVer"][0]),
    ]
    save_panel(ev.gt_512, cols, ev.test_names, OUT_ROOT / f"gallery_esc_sub-{sub:02d}_first12.jpg", FIRST_12)
    save_panel(ev.gt_512, cols, ev.test_names, OUT_ROOT / f"gallery_esc_sub-{sub:02d}_spaced12.jpg", SPACED_12)
    json.dump({k: v[1] for k, v in arms.items()}, open(OUT_ROOT / f"metrics_esc_sub-{sub:02d}.json", "w"), indent=2)
    print(f"[DONE ESC sub-{sub:02d}] total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=int, required=True)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    run_ablation(sub=args.sub, dev="cuda:0", num_steps=args.steps, batch_size=args.bs)
