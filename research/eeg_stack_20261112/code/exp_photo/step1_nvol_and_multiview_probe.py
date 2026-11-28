"""Step 1 (Gate 1): Extract Multi-Layer CLIP-ViT-H/14 NVOL targets + Precompute Multi-View EEG
(Precision-Weighted ERP + Single-Trial Induced Time-Frequency Power + Multi-Window Log-SPD Covariance)
and run an exact Gate-1 Ridge probe to measure:
  1. Which intermediate CLIP-ViT-H/14 layers (NVOL: L10, L14, L18, L22, L26, L30) beat final L32?
  2. How much do Single-Trial Induced Spectral Power + Multi-Window SPD Covariance add over ERP alone?
  3. Can we bridge Multi-Layer NVOL -> F, H14, and Plus16 with much higher fidelity?

100% Zero Evaluator Leakage: Uses ONLY LAION CLIP-ViT-H/14 (never DINOv2 / OpenAI CLIP / CNNs).
"""
import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from scipy.signal import butter, sosfiltfilt, hilbert
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPVisionModelWithProjection

ImageFile.LOAD_TRUNCATED_IMAGES = True

RAD = Path(os.environ.get("RAD_ROOT", "/path/to/rad"))
PREP = RAD / "data/prep"
IMG_ROOT = RAD / "data/things-eeg/Image_set"
H14_DIR = RAD / "models/CLIP-ViT-H-14-laion2B-s32B-b79K"
TGT_DIR = RAD / "runs/photo_eeg/targets"
FEAT_DIR = RAD / "runs/photo_eeg/multiview_eeg"
TGT_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR.mkdir(parents=True, exist_ok=True)

NVOL_LAYERS = [10, 14, 18, 22, 26, 30]


def nz(x, dim=-1):
    return F.normalize(x.float(), dim=dim)


def resolve_img_path(rel_path: str) -> Path:
    p = IMG_ROOT / rel_path
    if p.exists():
        return p
    p2 = IMG_ROOT / rel_path.replace("train_images/", "training_images/")
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Missing image: {rel_path}")


class FastImgDataset(Dataset):
    def __init__(self, rel_paths):
        self.paths = [str(resolve_img_path(p)) for p in rel_paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            im = Image.open(self.paths[idx]).convert("RGB").resize((224, 224), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 255.0
        except Exception:
            arr = np.full((224, 224, 3), 0.5, dtype=np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1)


@torch.inference_mode()
def extract_nvol_targets(dev: str = "cuda:0"):
    """Extract multi-layer NVOL pooled [N, 1280] + spatial 2x2 [N, 4, 1280] from LAION CLIP-ViT-H/14.
    Also extracts 32x32 RGB + Sobel Edge map for explicit 2D structure decoding!
    """
    out_tr = TGT_DIR / "nvol_h14_train.pt"
    out_te = TGT_DIR / "nvol_h14_test.pt"
    if out_tr.exists() and out_te.exists():
        print(f"[CACHED] {out_tr} & {out_te}", flush=True)
        return

    t0 = time.time()
    vis = CLIPVisionModelWithProjection.from_pretrained(str(H14_DIR), torch_dtype=torch.float16).to(dev).eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)

    tr_paths = json.loads((PREP / "train_ids.json").read_text())["paths"]
    te_paths = json.loads((PREP / "test_ids.json").read_text())["paths"]

    def run_split(paths, split_name):
        N = len(paths)
        cls_out = {L: torch.empty((N, 1280), dtype=torch.float16) for L in NVOL_LAYERS}
        avg_out = {L: torch.empty((N, 1280), dtype=torch.float16) for L in NVOL_LAYERS}
        sp2_out = {L: torch.empty((N, 4, 1280), dtype=torch.float16) for L in (14, 22)}
        rgb32 = torch.empty((N, 3, 32, 32), dtype=torch.float16)
        edge32 = torch.empty((N, 1, 32, 32), dtype=torch.float16)

        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev).view(1, 1, 3, 3) / 4.0
        ky = kx.transpose(2, 3)

        dl = DataLoader(FastImgDataset(paths), batch_size=128, shuffle=False, num_workers=6, pin_memory=True)
        pos = 0
        for xb in dl:
            bs = xb.shape[0]
            sl = slice(pos, pos + bs)
            xb = xb.to(dev, non_blocking=True)
            x32 = F.interpolate(xb, size=(32, 32), mode="area")
            rgb32[sl] = x32.half().cpu()
            gray = (0.299 * xb[:, 0:1] + 0.587 * xb[:, 1:2] + 0.114 * xb[:, 2:3])
            gx = F.conv2d(gray, kx, padding=1)
            gy = F.conv2d(gray, ky, padding=1)
            mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            edge32[sl] = F.interpolate(mag, size=(32, 32), mode="area").half().cpu()

            xn = ((xb - mean) / std).half()
            out = vis(pixel_values=xn, output_hidden_states=True)
            hs = out.hidden_states
            for L in NVOL_LAYERS:
                hL = hs[L].float()
                cls_out[L][sl] = nz(hL[:, 0, :], dim=-1).half().cpu()
                avg_out[L][sl] = nz(hL[:, 1:, :].mean(dim=1), dim=-1).half().cpu()
                if L in sp2_out:
                    g = hL[:, 1:, :].transpose(1, 2).reshape(-1, 1280, 16, 16)
                    g2 = F.avg_pool2d(g, 8).permute(0, 2, 3, 1).reshape(-1, 4, 1280)
                    sp2_out[L][sl] = nz(g2, dim=-1).half().cpu()
            pos += bs
            if pos % 5120 == 0 or pos == N:
                print(f"  [NVOL {split_name}] {pos}/{N} ({time.time()-t0:.1f}s)", flush=True)
        return {"cls": cls_out, "avg": avg_out, "sp2": sp2_out, "rgb32": rgb32, "edge32": edge32}

    d_tr = run_split(tr_paths, "train")
    d_te = run_split(te_paths, "test")
    torch.save(d_tr, out_tr)
    torch.save(d_te, out_te)
    print(f"[SAVED] NVOL targets ({time.time()-t0:.1f}s)", flush=True)


def extract_multiview_eeg_subject(sub: int, fs: float = 250.0):
    """Extract 3 complementary neural views for one subject (strictly single-trial safe, zero test-batch TTA!):
      1. erp_prec : [N, 17, 250] robust precision-weighted ERP (M1a inverse-variance per trial)
      2. tf_pow   : [N, 5, 17, 25] SINGLE-TRIAL induced bandpower envelope (theta/alpha/beta/low-gamma/high-gamma)
                    computed BEFORE averaging across repeats so non-phase-locked oscillations survive!
      3. spd_cov  : [N, 4, 153] multi-window Log-Euclidean Riemannian spatial covariance (V1/V2, V4, LOC, IT)
                    computed per trial, averaged across repeats, then matrix-log upper triangle!
    """
    out_p = FEAT_DIR / f"mv_sub-{sub:02d}.pt"
    if out_p.exists():
        return torch.load(out_p, map_location="cpu", weights_only=False)

    t0 = time.time()
    bands = [(4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 55.0), (55.0, 95.0)]
    soses = [butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos") for lo, hi in bands]
    # 4 cortical time windows in 250Hz samples (assuming t=0 is at sample 50 = 200ms pre-stimulus baseline, or 0..250 covering 0..1000ms)
    # In THINGS-EEG2 prep (250 samples = 0..1000ms post-stimulus!):
    # w0: 50-140ms (12:35), w1: 140-260ms (35:65), w2: 260-440ms (65:110), w3: 440-720ms (110:180)
    wins = [(12, 35), (35, 65), (65, 110), (110, 180)]
    tri_r, tri_c = np.triu_indices(17)

    def proc_array(arr_mmap):
        # arr_mmap: [N, R, 17, 250]
        N, R, C, T = arr_mmap.shape
        erp_out = np.empty((N, C, T), dtype=np.float32)
        tf_out = np.empty((N, len(bands), C, 25), dtype=np.float32)
        spd_out = np.empty((N, len(wins), 153), dtype=np.float32)

        chunk = 512 if N > 500 else N
        for st in range(0, N, chunk):
            ed = min(N, st + chunk)
            x = np.asarray(arr_mmap[st:ed], dtype=np.float32)  # [B, R, 17, 250]
            B = ed - st

            # 1. Precision-weighted robust ERP (inverse per-trial RMS variance weighting, clamped)
            var_t = np.mean(x * x, axis=(2, 3), keepdims=True)  # [B, R, 1, 1]
            med_v = np.median(var_t, axis=1, keepdims=True) + 1e-6
            w_t = 1.0 / np.clip(var_t / med_v, 0.35, 4.0)
            w_t = w_t / np.sum(w_t, axis=1, keepdims=True)
            erp = np.sum(x * w_t, axis=1)  # [B, 17, 250]
            erp_out[st:ed] = erp

            # 2. Single-trial induced time-frequency log-power (computed per trial BEFORE repeat average!)
            for bi, sos in enumerate(soses):
                xf = sosfiltfilt(sos, x, axis=-1)
                # Instantaneous power via squared envelope -> downsample 250 -> 25 (40ms bins)
                pw = (xf * xf).reshape(B, R, C, 25, 10).mean(axis=-1)  # [B, R, 17, 25]
                # Average power across repeats (preserves non-phase-locked induced activity!)
                pw_avg = np.sum(pw * w_t, axis=1)  # [B, 17, 25]
                tf_out[st:ed, bi] = np.log1p(np.maximum(pw_avg, 0.0))

            # 3. Multi-window Log-Euclidean Riemannian SPD Spatial Covariance
            eye17 = np.eye(C, dtype=np.float32)[None, :, :]
            for wi, (a, b) in enumerate(wins):
                xw = x[:, :, :, a:b]  # [B, R, 17, Tw]
                xw = xw - xw.mean(axis=-1, keepdims=True)
                # Per-trial covariance [B, R, 17, 17], precision-averaged across repeats
                cov_r = np.einsum("brct,brdt->brcd", xw, xw) / max(1, (b - a - 1))
                cov = np.sum(cov_r * w_t, axis=1)  # [B, 17, 17]
                # Shrinkage toward trace-scaled identity for guaranteed SPD stability
                tr = np.trace(cov, axis1=-2, axis2=-1)[:, None, None] / C
                cov_reg = 0.90 * cov + 0.10 * (tr + 1e-4) * eye17
                # Matrix logarithm via symmetric eigendecomposition
                evals, evecs = np.linalg.eigh(cov_reg)
                log_e = np.log(np.clip(evals, 1e-6, None))
                log_cov = np.einsum("bij,bj,bkj->bik", evecs, log_e, evecs)
                # Scale off-diagonals by sqrt(2) for exact Frobenius-Riemannian metric
                vec = log_cov[:, tri_r, tri_c]
                off = (tri_r != tri_c)
                vec[:, off] *= np.sqrt(2.0)
                spd_out[st:ed, wi] = vec
        return erp_out, tf_out, spd_out

    tr_mm = np.load(PREP / f"sub-{sub:02d}_train.npy", mmap_mode="r")
    te_mm = np.load(PREP / f"sub-{sub:02d}_test.npy", mmap_mode="r")
    erp_tr, tf_tr, spd_tr = proc_array(tr_mm)
    erp_te, tf_te, spd_te = proc_array(te_mm)

    pack = {
        "erp_tr": torch.from_numpy(erp_tr).half(),
        "tf_tr": torch.from_numpy(tf_tr).half(),
        "spd_tr": torch.from_numpy(spd_tr).half(),
        "erp_te": torch.from_numpy(erp_te).half(),
        "tf_te": torch.from_numpy(tf_te).half(),
        "spd_te": torch.from_numpy(spd_te).half(),
    }
    torch.save(pack, out_p)
    print(f"  [MV-EEG sub-{sub:02d}] saved in {time.time()-t0:.1f}s | erp={tuple(erp_tr.shape)} tf={tuple(tf_tr.shape)} spd={tuple(spd_tr.shape)}", flush=True)
    return pack


@torch.inference_mode()
def run_gate1_probe(subs=(8, 10), dev: str = "cuda:0"):
    """Gate 1 Scientific Check:
      1. Compare ERP vs ERP+InducedTF vs ERP+SPD vs ALL-3 on 200-way retrieval!
      2. Compare CLIP-ViT-H/14 layers L10, L14, L18, L22, L26, L30 vs L32(H14) vs F!
      3. Check if Multi-Layer NVOL fusion beats single-layer H14 & boosts F!
    """
    nvol_tr = torch.load(TGT_DIR / "nvol_h14_train.pt", map_location="cpu", weights_only=False)
    nvol_te = torch.load(TGT_DIR / "nvol_h14_test.pt", map_location="cpu", weights_only=False)
    F_tr = torch.from_numpy(np.load(PREP / "F_train.npy")).float()
    F_te = torch.from_numpy(np.load(PREP / "F_test.npy")).float()
    H_tr = nz(torch.from_numpy(np.load(TGT_DIR / "h14_fin_train.npy")).float())
    H_te = nz(torch.from_numpy(np.load(TGT_DIR / "h14_fin_test.npy")).float())

    idx = torch.arange(200, device=dev)

    def ridge_eval(Xtr, Xte, Ytr, Yte, lam_scale=1.0):
        mu_x = Xtr.mean(0, keepdim=True)
        sd_x = Xtr.std(0, keepdim=True).clamp_min(1e-5)
        Xtr_n = (Xtr - mu_x) / sd_x
        Xte_n = (Xte - mu_x) / sd_x
        mu_y = Ytr.mean(0, keepdim=True)
        Yc = Ytr - mu_y
        # Dual or primal Ridge depending on D
        D = Xtr_n.shape[1]
        lam = float(D * lam_scale)
        W = torch.linalg.solve(Xtr_n.T @ Xtr_n + lam * torch.eye(D, device=dev), Xtr_n.T @ Yc)
        pred = mu_y + Xte_n @ W
        pc = nz(pred - mu_y)
        gc = nz(Yte - mu_y)
        sim = pc @ gc.T
        t1 = (sim.argmax(-1) == idx).float().mean().item() * 100.0
        t5 = (sim.topk(5, -1).indices == idx[:, None]).any(-1).float().mean().item() * 100.0
        cos = float((pc * gc).sum(-1).mean().item())
        return t1, t5, cos, sim, pred

    for s in subs:
        mv = extract_multiview_eeg_subject(s)
        # Compact ERP slice [10:190] downsampled 2x -> 17*90 = 1530 dims
        e_tr = mv["erp_tr"].float()[:, :, 10:190].reshape(16540, 17, 90, 2).mean(-1).reshape(16540, -1).to(dev)
        e_te = mv["erp_te"].float()[:, :, 10:190].reshape(200, 17, 90, 2).mean(-1).reshape(200, -1).to(dev)
        # Induced TF: 5*17*18 = 1530 dims (bins 1..19 = 40..760ms)
        t_tr = mv["tf_tr"].float()[:, :, :, 1:19].reshape(16540, -1).to(dev)
        t_te = mv["tf_te"].float()[:, :, :, 1:19].reshape(200, -1).to(dev)
        # SPD: 4*153 = 612 dims
        s_tr = mv["spd_tr"].float().reshape(16540, -1).to(dev)
        s_te = mv["spd_te"].float().reshape(200, -1).to(dev)

        print(f"\n================ GATE 1 PROBE: sub-{s:02d} ================")
        # 1. Ablate EEG feature views on F target
        Ft_d, Ftr_d = F_te.to(dev), F_tr.to(dev)
        for name, X1, X2 in [
            ("ERP_only", e_tr, e_te),
            ("InducedTF_only", t_tr, t_te),
            ("SPD_Cov_only", s_tr, s_te),
            ("ERP+InducedTF", torch.cat([e_tr, t_tr], 1), torch.cat([e_te, t_te], 1)),
            ("ERP+SPD", torch.cat([e_tr, s_tr], 1), torch.cat([e_te, s_te], 1)),
            ("ALL3(ERP+TF+SPD)", torch.cat([e_tr, t_tr, s_tr], 1), torch.cat([e_te, t_te, s_te], 1)),
        ]:
            t1, t5, cos, _, _ = ridge_eval(X1, X2, Ftr_d, Ft_d, lam_scale=15.0)
            print(f"  [EEG-View -> F] {name:18s}: T1={t1:5.1f}% T5={t5:5.1f}% cent_cos={cos:.4f}")

        # 2. Layer-wise NVOL sweep using ALL3(ERP+TF+SPD)
        Xall_tr = torch.cat([e_tr, t_tr, s_tr], 1)
        Xall_te = torch.cat([e_te, t_te, s_te], 1)
        sims = {}
        preds_nvol = []
        ytr_nvol = []
        for L in NVOL_LAYERS:
            Ytr = nz(0.5 * nvol_tr["cls"][L].float() + 0.5 * nvol_tr["avg"][L].float()).to(dev)
            Yte = nz(0.5 * nvol_te["cls"][L].float() + 0.5 * nvol_te["avg"][L].float()).to(dev)
            t1, t5, cos, sim, pred = ridge_eval(Xall_tr, Xall_te, Ytr, Yte, lam_scale=15.0)
            sims[f"L{L}"] = sim
            preds_nvol.append(nz(pred - Ytr.mean(0, keepdim=True)))
            ytr_nvol.append(Ytr)
            print(f"  [NVOL Layer] H14-L{L:02d} (cls+avg) : T1={t1:5.1f}% T5={t5:5.1f}% cent_cos={cos:.4f}")
        t1_h, t5_h, cos_h, sim_h, _ = ridge_eval(Xall_tr, Xall_te, H_tr.to(dev), H_te.to(dev), lam_scale=15.0)
        print(f"  [NVOL Layer] H14-L32 (final)   : T1={t1_h:5.1f}% T5={t5_h:5.1f}% cent_cos={cos_h:.4f}")

        # Multi-NVOL fused similarity
        sim_sum = sum(sims[f"L{L}"] for L in (14, 18, 22, 26, 30)) + sim_h
        t1_m = (sim_sum.argmax(-1) == idx).float().mean().item() * 100.0
        t5_m = (sim_sum.topk(5, -1).indices == idx[:, None]).any(-1).float().mean().item() * 100.0
        print(f"  [NVOL FUSED] L14+18+22+26+30+32: T1={t1_m:5.1f}% T5={t5_m:5.1f}%")

        # 3. Check 2D RGB32 & Edge32 spatial decoding correlation!
        for tname in ("rgb32", "edge32"):
            Ytr = nvol_tr[tname].float().flatten(1).to(dev)
            Yte = nvol_te[tname].float().flatten(1).to(dev)
            mu_y = Ytr.mean(0, keepdim=True)
            mu_x = Xall_tr.mean(0, keepdim=True)
            sd_x = Xall_tr.std(0, keepdim=True).clamp_min(1e-5)
            Xn1, Xn2 = (Xall_tr - mu_x) / sd_x, (Xall_te - mu_x) / sd_x
            D = Xn1.shape[1]
            W = torch.linalg.solve(Xn1.T @ Xn1 + (D * 30.0) * torch.eye(D, device=dev), Xn1.T @ (Ytr - mu_y))
            pred = mu_y + Xn2 @ W
            # Per-image Pearson correlation!
            p0 = pred - pred.mean(1, keepdim=True)
            g0 = Yte - Yte.mean(1, keepdim=True)
            r = (nz(p0) * nz(g0)).sum(-1).mean().item()
            print(f"  [2D Geometry] {tname:18s}: mean per-image Pearson r={r:.4f}")


if __name__ == "__main__":
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    extract_nvol_targets(dev=dev)
    run_gate1_probe(subs=(8, 10), dev=dev)
