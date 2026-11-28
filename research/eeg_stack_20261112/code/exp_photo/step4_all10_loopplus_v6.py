"""Step 4: PhotoEEG-LoopPlus (V6) — Full 10-Subject Confirmation (B5 Full-Stack & Strict Single-Subject O8).

Strict Experimental Symmetry & Hygiene:
  - 100% Zero Evaluator Leakage: DINOv2-base, OpenAI CLIP-ViT-L/14, Inception-v3, EfficientNet-B1,
    AlexNet(2/5), SSIM, and PixCorr are NEVER touched during bridging, closed-loop feedback, prompting,
    or candidate verification.
  - Identical Stage-1 Blueprint (run_stage1_both), Identical Engine (SDXL-Base-1.0 18-step DPM++ 2M Karras),
    Identical Blind Evaluator (PhotoFidelityEvaluator), and Strictly Compute-Matched Sel6 (6 SDXL-Base draws)
    against published V5 PhotoEEG-Cascade (photoeeg_cascade_all10_{b5,o8}.json)!
  - Strict Track Separation:
      * Track A (b5): Full-Stack B5 (cone_b5_w1.00 + lat512_b5_v2_n0.80) + 5-fold concept-disjoint XBrain-NVOL
        (Super-L14/L18 + Edge32/RGB32) in the verifier, strictly single-subject test inference.
      * Track B (o8): Strict Single-Subject O8 (cone_o8_w1.00 + lat512_o8_v2_n0.80) + 100% train-image-only
        Ridge bridges (O8->H14, O8->Plus16, O8->L14, O8->L18). ZERO cross-subject EEG models or features!
  - Exact Paired 10-Subject Statistics (two-sided paired t-test, 95% t-CI, Cohen's d, 19-metric Holm-Bonferroni FWER)
    directly against saved V5 P3_Cascade_Sel6, B1_TurboF_Sel6, and B0_TurboF_1Draw!
"""
import os
import sys
import json
import math
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

RAD = Path(os.environ.get("RAD_ROOT", "/path/to/rad"))
for sub in ("code/exp_photo", "code/Brain-HIVE", "code/rad", "code/exp"):
    p = str(RAD / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from train_photoeeg_encoders import nz
from train_strong_h14_and_diag import calibrate_h14
from run_v4_photo_ultra import PhotoUltraSDXLBase
from run_v5_cascade_photo import build_b5_openvocab_prompts
from run_all10_photocascade import run_stage1_both, save_panel, holm_bonferroni, FIRST_12, SPACED_12
from step3_v6_nvol_photo_renderer import fit_train_only_bridges
from step3b_v6_loopplus_clean import extract_plus16_from_u8
from step3c_v6_escape_ablation import MultiModeVerifierV6, NEG_CLEAN
from eval_photo_suite import PhotoFidelityEvaluator

NVOL_DIR = RAD / "runs/photo_eeg/nvol_v6"
V6_CACHE = RAD / "runs/photo_eeg/v6_renders"
OUT_ROOT = RAD / "runs/photo_eeg/all10_loopplus_v6"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

METRIC_KEYS = [
    "dino_t1", "dino_t5", "dino_2way", "dino_cos", "dino_patch_cos",
    "clip_img200_t1", "clip_img200_t5", "zs_obj200_t1", "zs_obj1823_t1", "coarse27_t1",
    "obj_crisp", "alex2", "alex5", "incep_2way", "clip_2way", "eff_dist",
    "color16_corr", "pixcorr", "ssim",
]


def get_arm_names(track: str):
    if track == "b5":
        return [
            "D1_Pass1_DualBal_1Draw",
            "L3_Pass2_LoopBoth_1Draw",
            "V6_LoopPlus_Sel6_Blend",
            "V6_LoopPlus_Sel6_NVOL",
            "V6_LoopPlus_Sel6_FVer",
        ]
    else:
        return [
            "D1_Pass1_DualBal_1Draw",
            "L3_Pass2_LoopBoth_1Draw",
            "V6_LoopPlus_Sel6_BlendO8",
            "V6_LoopPlus_Sel6_FVer",
        ]


def run_worker(track: str, subs: list, pool_mode: str = "clean6", use_clean_neg: bool = False,
               dev: str = "cuda:0", num_steps: int = 18, batch_size: int = 8):
    if track == "b5":
        cond_dir, low_tag = "cone_b5_w1.00", "lat512_b5_v2_n0.80"
    elif track == "o8":
        cond_dir, low_tag = "cone_o8_w1.00", "lat512_o8_v2_n0.80"
    else:
        raise ValueError(f"Unknown track: {track}")

    t_dir = OUT_ROOT / track
    t_dir.mkdir(parents=True, exist_ok=True)
    neg_p = NEG_CLEAN if use_clean_neg else (
        "clay, plastic, 3d render, blurry, low contrast, muddy, monochrome, abstract, distorted, ugly, artifact"
    )

    # Filter out already-completed subjects (metrics JSON exists -> instant resume!)
    todo_subs = [s for s in subs if not (t_dir / f"metrics_sub-{s:02d}.json").exists()]
    if not todo_subs:
        print(f"[SKIP] All requested subjects {subs} already finished for track={track}", flush=True)
        return

    pack = torch.load(NVOL_DIR / "xbrain_nvol_all10_preds.pt", map_location="cpu", weights_only=False)
    br = fit_train_only_bridges(dev=dev)
    means = {k: v.float() for k, v in pack["means"].items()}
    mu_F, mu_H, mu_P = br["mu_F"], br["mu_H"], br["mu_P"]
    W_fh, W_f14, W_f18 = br["W_fh"], br["W_f14"], br["W_f18"]
    W_fp, V_p = br["W_fp"], br["V_p"]
    p16_c_norm = br["p16_c_norm"]
    h14_raw_norm = br["h14_raw_norm"]

    # Pass 1: Obtain Stage-1 B1 blueprints for all todo_subs, then free Turbo VRAM completely!
    shm_s1 = Path(os.environ.get("TMPDIR", "/tmp")) / "s1_cache"
    shm_s1.mkdir(parents=True, exist_ok=True)
    s1_map = {}
    for s in todo_subs:
        p_s1 = V6_CACHE / f"s1_{track}_sub-{s:02d}.pt"
        p_shm = shm_s1 / f"s1_{track}_sub-{s:02d}.pt"
        if p_s1.exists():
            d1 = torch.load(p_s1, map_location="cpu", weights_only=False)
            s1_map[s] = (d1["im_b1"], d1["h14_b1"])
            print(f"  [REUSED S1] {p_s1}", flush=True)
        elif p_shm.exists():
            d1 = torch.load(p_shm, map_location="cpu", weights_only=False)
            s1_map[s] = (d1["im_b1"], d1["h14_b1"])
            print(f"  [REUSED SHM S1] {p_shm}", flush=True)
        else:
            c_f = torch.from_numpy(np.load(RAD / f"runs/cond/{cond_dir}/sub-{s:02d}.npy")).float()
            z0_ridge = torch.from_numpy(np.load(RAD / f"runs/low/sub-{s:02d}/{low_tag}.npy")).float()
            _, im_b1, h14_b1 = run_stage1_both(c_f, z0_ridge, mu_F, sub_id=s, dev=dev)
            s1_map[s] = (im_b1, h14_b1)
            torch.save({"im_b1": im_b1, "h14_b1": h14_b1}, p_shm)

    # Load frozen IP-Adapter-Plus Resampler ONCE for exact Pass-1 -> Pass-2 Plus16 closed-loop feedback
    from diffusers import StableDiffusionXLPipeline
    p_tmp = StableDiffusionXLPipeline.from_pretrained(str(RAD / "models/sdxl-turbo"), torch_dtype=torch.float16, variant="fp16")
    p_tmp.load_ip_adapter(str(RAD / "models/IP-Adapter"), subfolder="sdxl_models",
                          weight_name="ip-adapter-plus_sdxl_vit-h.safetensors", image_encoder_folder=None)
    resampler = p_tmp.unet.encoder_hid_proj.image_projection_layers[0].to(dev, dtype=torch.float16).eval()
    del p_tmp
    torch.cuda.empty_cache()

    gen = PhotoUltraSDXLBase(dev=dev)
    ver = MultiModeVerifierV6(gen.vae, means, dev=dev)
    ev = PhotoFidelityEvaluator(dev)

    for s in todo_subs:
        t0 = time.time()
        ver._fcache.clear()
        s_idx = s - 1
        im_b1, h14_b1 = s1_map[s]
        c_f = torch.from_numpy(np.load(RAD / f"runs/cond/{cond_dir}/sub-{s:02d}.npy")).float()
        z0_ridge = torch.from_numpy(np.load(RAD / f"runs/low/sub-{s:02d}/{low_tag}.npy")).float()

        @torch.inference_mode()
        def enc_u8(u8_t):
            z = torch.empty((len(u8_t), 4, 64, 64), dtype=torch.float32)
            for j in range(0, len(u8_t), 5):
                sl = slice(j, min(len(u8_t), j + 5))
                xb = (u8_t[sl].to(dev).float() / 255.0) * 2.0 - 1.0
                z[sl] = (gen.vae.encode(xb).latent_dist.mean * gen.vae.config.scaling_factor).cpu()
            return z

        z_draft = enc_u8(im_b1)
        h_from_f = nz(mu_H + (c_f - mu_F) @ W_fh)
        h_casc = nz(0.75 * h_from_f + 0.25 * nz(h14_b1.float()))
        h_c16 = calibrate_h14(h_casc, mu_H, h14_raw_norm, angle_gain=1.60)

        dp_dir = nz(((c_f - mu_F) @ W_fp) @ V_p.T)
        p16_108 = mu_P + (dp_dir * (p16_c_norm * 1.08)).view(200, 16, 2048)

        # Track-clean NVOL verifier targets (ZERO cross-subject XBrain features in O8!)
        if track == "b5":
            super_l14 = nz(0.65 * nz(pack["test_ens"]["l14"][s_idx].float()) + 0.35 * nz((c_f - mu_F) @ W_f14))
            super_l18 = nz(0.65 * nz(pack["test_ens"]["l18"][s_idx].float()) + 0.35 * nz((c_f - mu_F) @ W_f18))
            tgts_sub = {
                "f": c_f, "h32": h_casc,
                "super_l14": super_l14, "super_l18": super_l18,
                "sp14": pack["test_ens"]["sp14"][s_idx].float(),
                "sp22": pack["test_ens"]["sp22"][s_idx].float(),
                "edge32": pack["test_ens"]["edge32"][s_idx].float(),
                "rgb32": pack["test_ens"]["rgb32"][s_idx].float(),
                "z0": z0_ridge,
            }
            p1_mode = "nvol_hier"
        else:
            # 100% strict single-subject O8 targets via train-image-only bridges!
            o8_l14 = nz((c_f - mu_F) @ W_f14)
            o8_l18 = nz((c_f - mu_F) @ W_f18)
            z_dummy_sp = torch.zeros((200, 4, 1280), dtype=torch.float32)
            z_dummy_e = torch.zeros((200, 1, 32, 32), dtype=torch.float32)
            z_dummy_r = torch.zeros((200, 3, 32, 32), dtype=torch.float32)
            tgts_sub = {
                "f": c_f, "h32": h_casc,
                "super_l14": o8_l14, "super_l18": o8_l18,
                "sp14": z_dummy_sp, "sp22": z_dummy_sp,
                "edge32": z_dummy_e, "rgb32": z_dummy_r,
                "z0": z0_ridge,
            }
            p1_mode = "blend_v6_o8"

        p_gen = ["a sharp realistic natural photograph, crisp object detail, natural lighting"] * 200
        p_ov, _, _ = build_b5_openvocab_prompts(h_casc, mu_H, margin_thresh=0.015)

        # Pass 1 (2 clean balanced Dual-IP draws, scale_plus <= 0.45)
        im_d1 = gen.generate(h_c16, p16_108, z0_lat=z_draft, prompts=p_gen, neg_prompt=neg_p,
                             scale_std=0.55, scale_plus=0.45, cfg_scale=5.3, num_steps=num_steps, strength=0.56,
                             early_anchor_steps=0, sub_id=s, draw_k=40, batch_size=batch_size)
        im_d2 = gen.generate(h_c16, p16_108, z0_lat=z_draft, prompts=p_ov, neg_prompt=neg_p,
                             scale_std=0.52, scale_plus=0.42, cfg_scale=5.4, num_steps=num_steps, strength=0.58,
                             early_anchor_steps=0, sub_id=s, draw_k=41, batch_size=batch_size)

        # Closed-Loop Pass-1 -> Pass-2 Dual Residual Push (H14 + Plus16, 100% zero evaluator leakage!)
        im_p1_best, _, best_h_img = ver.select_best([im_d1, im_d2], tgts_sub, mode=p1_mode)
        best_p16_img = extract_plus16_from_u8(im_p1_best, ver.vis, resampler, dev=dev)

        dh_tgt = nz(h_from_f - mu_H)
        dh_img = nz(best_h_img - mu_H)
        dh_miss = dh_tgt - (dh_tgt * dh_img).sum(-1, keepdim=True) * dh_img
        h_loop_18 = calibrate_h14(nz(h_casc + 0.45 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.80)
        h_loop_20 = calibrate_h14(nz(h_casc + 0.55 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.95)
        h_dir_loop = calibrate_h14(nz(h_from_f + 0.45 * dh_miss), mu_H, h14_raw_norm, angle_gain=1.85)

        dp_img = nz((best_p16_img - mu_P).flatten(1))
        dp_miss = dp_dir - (dp_dir * dp_img).sum(-1, keepdim=True) * dp_img
        p16_loop_110 = mu_P + (nz(dp_dir + 0.35 * dp_miss) * (p16_c_norm * 1.10)).view(200, 16, 2048)

        # Pass 2 (4 clean Closed-Loop Dual-IP draws -> total pool = strictly 6 SDXL-Base draws!)
        im_l2 = gen.generate(h_loop_18, p16_loop_110, z0_lat=z_draft, prompts=p_gen, neg_prompt=neg_p,
                             scale_std=0.52, scale_plus=0.48, cfg_scale=5.4, num_steps=num_steps, strength=0.58,
                             early_anchor_steps=0, sub_id=s, draw_k=43, batch_size=batch_size)
        im_l3 = gen.generate(h_loop_20, p16_loop_110, z0_lat=z_draft, prompts=p_gen, neg_prompt=neg_p,
                             scale_std=0.60, scale_plus=0.40, cfg_scale=5.5, num_steps=num_steps, strength=0.52,
                             early_anchor_steps=0, sub_id=s, draw_k=44, batch_size=batch_size)

        if pool_mode == "clean6":
            im_l1 = gen.generate(h_loop_18, p16_108, z0_lat=z_draft, prompts=p_gen, neg_prompt=neg_p,
                                 scale_std=0.55, scale_plus=0.45, cfg_scale=5.4, num_steps=num_steps, strength=0.56,
                                 early_anchor_steps=0, sub_id=s, draw_k=42, batch_size=batch_size)
            im_l4 = gen.generate(h_loop_18, p16_loop_110, z0_lat=z_draft, prompts=p_ov, neg_prompt=neg_p,
                                 scale_std=0.50, scale_plus=0.42, cfg_scale=5.4, num_steps=num_steps, strength=0.62,
                                 early_anchor_steps=0, sub_id=s, draw_k=45, batch_size=batch_size)
            pool6 = [im_d1, im_d2, im_l1, im_l2, im_l3, im_l4]
        elif pool_mode == "escape6":
            im_e1 = gen.generate(h_dir_loop, p16_loop_110, z0_lat=z0_ridge, prompts=p_gen, neg_prompt=neg_p,
                                 scale_std=0.56, scale_plus=0.44, cfg_scale=5.2, num_steps=num_steps, strength=0.76,
                                 early_anchor_steps=3, early_anchor_gain=0.14, early_anchor_lp=10,
                                 sub_id=s, draw_k=46, batch_size=batch_size)
            im_e2 = gen.generate(h_loop_18, p16_loop_110, z0_lat=z_draft, prompts=p_ov, neg_prompt=neg_p,
                                 scale_std=0.52, scale_plus=0.42, cfg_scale=5.4, num_steps=num_steps, strength=0.70,
                                 early_anchor_steps=0, sub_id=s, draw_k=47, batch_size=batch_size)
            pool6 = [im_d1, im_d2, im_l2, im_l3, im_e1, im_e2]
        else:
            raise ValueError(pool_mode)

        sub_metrics = {}
        eval_arms = [
            ("D1_Pass1_DualBal_1Draw", im_d1, None),
            ("L3_Pass2_LoopBoth_1Draw", im_l3, None),
        ]
        if track == "b5":
            im_blend, h_bl, _ = ver.select_best(pool6, tgts_sub, mode="blend_v6")
            im_nvol, h_nv, _ = ver.select_best(pool6, tgts_sub, mode="nvol_hier")
            im_fver, h_fv, _ = ver.select_best(pool6, tgts_sub, mode="v5_orig")
            eval_arms += [
                ("V6_LoopPlus_Sel6_Blend", im_blend, h_bl),
                ("V6_LoopPlus_Sel6_NVOL", im_nvol, h_nv),
                ("V6_LoopPlus_Sel6_FVer", im_fver, h_fv),
            ]
        else:
            im_blo8, h_bo, _ = ver.select_best(pool6, tgts_sub, mode="blend_v6_o8")
            im_fver, h_fv, _ = ver.select_best(pool6, tgts_sub, mode="v5_orig")
            eval_arms += [
                ("V6_LoopPlus_Sel6_BlendO8", im_blo8, h_bo),
                ("V6_LoopPlus_Sel6_FVer", im_fver, h_fv),
            ]

        # Same-engine calibration check: also log B1_TurboF_Sel6 on sub-08/01 if needed
        for aname, imgs_a, hist in eval_arms:
            torch.cuda.empty_cache()
            m = ev.evaluate(imgs_a, compute_lowlevel=True)
            if hist is not None:
                m["cand_hist"] = hist
            sub_metrics[aname] = m
            print(
                f"  [V6-ALL10 {track.upper()} s{s:02d} {aname:26s}] | "
                f"DINO={m['dino_t1']:5.2f}% T5={m['dino_t5']:5.2f}% cos={m['dino_cos']:.3f} p8={m['dino_patch_cos']:.3f} | "
                f"CLIP={m['clip_img200_t1']:5.2f}% ZS200={m['zs_obj200_t1']:5.2f}% ZS1823={m['zs_obj1823_t1']:4.2f}% | "
                f"A2/5={m['alex2']:4.1f}/{m['alex5']:4.1f} Inc={m['incep_2way']:4.1f} 2wC={m['clip_2way']:4.1f} "
                f"Eff={m['eff_dist']:.3f} Pix={m['pixcorr']:.3f} SSIM={m['ssim']:.3f}"
                + (f" hist={hist}" if hist is not None else ""),
                flush=True,
            )

        # Save publication uncherry-picked galleries for canonical subjects (sub-01, sub-08, sub-10)
        if s in (1, 8, 10):
            if track == "b5":
                cols = [
                    ("Stage1 TurboF (B1)", im_b1),
                    ("Pass1 Dual (D1)", im_d1),
                    ("Pass2 LoopBoth (L3)", im_l3),
                    ("V6 LoopPlus (Blend)", im_blend),
                    ("V6 LoopPlus (NVOL)", im_nvol),
                    ("V6 LoopPlus (FVer)", im_fver),
                ]
            else:
                cols = [
                    ("Stage1 O8 TurboF (B1)", im_b1),
                    ("Pass1 O8 Dual (D1)", im_d1),
                    ("Pass2 O8 LoopBoth (L3)", im_l3),
                    ("V6 O8 LoopPlus (Blend)", im_blo8),
                    ("V6 O8 LoopPlus (FVer)", im_fver),
                ]
            save_panel(ev.gt_512, cols, ev.test_names, t_dir / f"gallery_v6_{track}_sub-{s:02d}_first12.jpg", FIRST_12)
            if s in (8, 10):
                save_panel(ev.gt_512, cols, ev.test_names, t_dir / f"gallery_v6_{track}_sub-{s:02d}_spaced12.jpg", SPACED_12)

        json.dump(
            {"track": track, "sub": s, "pool_mode": pool_mode, "use_clean_neg": use_clean_neg, "arms": sub_metrics},
            open(t_dir / f"metrics_sub-{s:02d}.json", "w"),
            indent=2,
        )
        # Immediately release subject tensors so RAM & disk stay minimal!
        del s1_map[s], z_draft, pool6, eval_arms
        torch.cuda.empty_cache()
        print(f"  [SAVED] {t_dir / f'metrics_sub-{s:02d}.json'} ({time.time()-t0:.1f}s)", flush=True)


def aggregate_track(track: str, v5_ref_json: Path = None):
    t_dir = OUT_ROOT / track
    arm_names = get_arm_names(track)
    per_arm = {}
    for arm in arm_names:
        rows = {}
        for s in range(1, 11):
            mp = t_dir / f"metrics_sub-{s:02d}.json"
            if not mp.exists():
                raise FileNotFoundError(f"Missing {mp}")
            d = json.load(open(mp))
            rows[f"sub-{s:02d}"] = {k: float(d["arms"][arm][k]) for k in METRIC_KEYS if k in d["arms"][arm]}
        summary = {}
        for k in METRIC_KEYS:
            vals = np.array([rows[f"sub-{s:02d}"][k] for s in range(1, 11)], dtype=np.float64)
            summary[k] = {
                "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                "min": float(vals.min()), "max": float(vals.max()),
            }
        per_arm[arm] = {"summary": summary, "by_subject": rows}

    # Load exact V5 published All-10 reference JSON for paired V6 vs V5 & V6 vs B1/B0 statistical tests!
    paired_stats = {}
    v5_arms = {}
    if v5_ref_json is not None and v5_ref_json.exists():
        v5_data = json.load(open(v5_ref_json))
        v5_arms = v5_data["arms"]
        primary_v6 = "V6_LoopPlus_Sel6_Blend" if track == "b5" else "V6_LoopPlus_Sel6_BlendO8"
        compare_v6 = [primary_v6, "V6_LoopPlus_Sel6_FVer", "L3_Pass2_LoopBoth_1Draw"]
        if track == "b5":
            compare_v6.insert(1, "V6_LoopPlus_Sel6_NVOL")
        ref_baselines = ["P3_Cascade_Sel6", "B1_TurboF_Sel6", "B0_TurboF_1Draw"]

        for a in compare_v6:
            for b in ref_baselines:
                p_raw_list = []
                tmp = {}
                for k in METRIC_KEYS:
                    va = np.array([per_arm[a]["by_subject"][f"sub-{s:02d}"][k] for s in range(1, 11)], dtype=np.float64)
                    vb = np.array([v5_arms[b]["by_subject"][f"sub-{s:02d}"][k] for s in range(1, 11)], dtype=np.float64)
                    diff = va - vb
                    mean_d = float(diff.mean())
                    sd_d = float(diff.std(ddof=1))
                    se_d = sd_d / math.sqrt(len(diff))
                    t_stat, p_val = stats.ttest_rel(va, vb)
                    t_crit = float(stats.t.ppf(0.975, df=len(diff) - 1))
                    cohen_d = mean_d / sd_d if sd_d > 1e-12 else 0.0
                    wins = int((diff > 0).sum()) if k != "eff_dist" else int((diff < 0).sum())
                    tmp[k] = {
                        "delta": mean_d, "sd": sd_d, "ci95": [mean_d - t_crit * se_d, mean_d + t_crit * se_d],
                        "t": float(t_stat), "p_raw": float(p_val), "cohen_d": float(cohen_d), "wins_of_10": wins,
                    }
                    p_raw_list.append(float(p_val))
                p_adj = holm_bonferroni(p_raw_list)
                for k, pa in zip(METRIC_KEYS, p_adj):
                    tmp[k]["p_holm"] = float(pa)
                paired_stats[f"{a}_vs_{b}"] = tmp

    out = {
        "track": track, "n_subjects": 10, "n_test_images_per_sub": 200,
        "arms": per_arm, "paired_vs_v5_and_turbo": paired_stats,
    }
    out_p = t_dir / f"photoeeg_loopplus_v6_all10_{track}.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"\n================ V6 LOOPPLUS ALL-10 SUMMARY ({track.upper()}) ================")
    for arm in arm_names:
        sm = per_arm[arm]["summary"]
        print(
            f"  {arm:26s} | DINO={sm['dino_t1']['mean']:5.2f}+-{sm['dino_t1']['sd']:4.2f}% "
            f"T5={sm['dino_t5']['mean']:5.2f}% p8={sm['dino_patch_cos']['mean']:.4f} | "
            f"CLIP={sm['clip_img200_t1']['mean']:5.2f}% ZS200={sm['zs_obj200_t1']['mean']:5.2f}% "
            f"ZS1823={sm['zs_obj1823_t1']['mean']:4.2f}% | "
            f"A2/5={sm['alex2']['mean']:4.2f}/{sm['alex5']['mean']:4.2f} Inc={sm['incep_2way']['mean']:4.2f} "
            f"2wC={sm['clip_2way']['mean']:4.2f} Eff={sm['eff_dist']['mean']:.4f} "
            f"Pix={sm['pixcorr']['mean']:.4f} SSIM={sm['ssim']['mean']:.4f}"
        )
    if paired_stats:
        print(f"\n--- Key Paired Deltas vs V5 & Turbo ({track.upper()}, N=10, Holm-Bonferroni) ---")
        for pname, st_d in paired_stats.items():
            if not (pname.endswith("_vs_P3_Cascade_Sel6") or pname.endswith("_vs_B1_TurboF_Sel6")):
                continue
            if not ("Blend" in pname or "NVOL" in pname or "FVer" in pname):
                continue
            print(f"  [{pname}]")
            for k in ("dino_t1", "dino_t5", "dino_cos", "dino_patch_cos", "clip_img200_t1", "zs_obj200_t1",
                      "alex2", "alex5", "incep_2way", "clip_2way", "eff_dist", "pixcorr", "ssim"):
                st = st_d[k]
                print(
                    f"    {k:16s}: delta={st['delta']:+7.4f} 95%CI=[{st['ci95'][0]:+7.4f},{st['ci95'][1]:+7.4f}] "
                    f"p_raw={st['p_raw']:.4g} p_holm={st['p_holm']:.4g} wins={st['wins_of_10']}/10"
                )
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", type=str, default="b5", choices=["b5", "o8"])
    ap.add_argument("--subs", type=str, default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--pool-mode", type=str, default="clean6", choices=["clean6", "escape6"])
    ap.add_argument("--clean-neg", action="store_true")
    ap.add_argument("--dev", type=str, default="cuda:0")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--v5-ref", type=str, default="")
    args = ap.parse_args()
    if args.aggregate:
        aggregate_track(args.track, Path(args.v5_ref) if args.v5_ref else None)
    else:
        subs = [int(x) for x in args.subs.split(",") if x.strip()]
        run_worker(args.track, subs, pool_mode=args.pool_mode, use_clean_neg=args.clean_neg,
                   dev=args.dev, num_steps=args.steps, batch_size=args.bs)
