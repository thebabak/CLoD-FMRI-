# clod_fmri_train.py
# Curriculum Learning for Low-Data fMRI Diffusion Modelling (CLoD-FMRI)
# Direct diffusion (Option A) on ROI time-series matrices (116x152)
#
# ✅ PDF-style curriculum (implemented):
#   Joint curriculum distribution:
#       P_k(i,t) ∝ w_data,k(i) * w_time,k(t)
#   (C1) Time-step curriculum (high-noise → low-noise emphasis by stage)
#   (C2) Time-step difficulty curriculum using running EMA loss per timestep t
#   (C3) Subject/data curriculum using subject easiness score s_data(i):
#       - Always includes temporal SNR proxy
#       - Optionally includes AE reconstruction error (easier = lower recon error)
#       - Optionally includes classifier prediction entropy (easier = lower entropy)
#
# Data: .npy arrays shaped (N, 116, 152)
#   health_121.npy, schz_27.npy, adhd_40.npy, bd_49.npy
#
# -----------------------------
# Windows PowerShell examples
# -----------------------------
# (Best) one line (files in same folder):
#   python clod_fmri_train.py --mode train --device cuda --amp --use_ema --save_ema --epochs 60 --batch_size 32 --outdir out --make_image_after_train
#
# Multi-line PowerShell uses backtick ` (NOT \):
#   python clod_fmri_train.py --mode train --device cuda --amp --use_ema --save_ema `
#     --health "health_121.npy" `
#     --schz   "schz_27.npy" `
#     --adhd   "adhd_40.npy" `
#     --bd     "bd_49.npy" `
#     --epochs 60 --batch_size 32 --outdir out --make_image_after_train
#
# Enable full PDF subject scoring (extra AE+CLF pre-training):
#   python clod_fmri_train.py --mode train --device cuda --amp --use_ema --save_ema `
#     --use_ae_score --ae_epochs 8 `
#     --use_clf_entropy --clf_epochs 8 `
#     --epochs 60 --batch_size 32 --outdir out --make_image_after_train
#
# Sample:
#   python clod_fmri_train.py --mode sample --device cuda --ckpt out\clod_fmri.pt --n_samples 8 --class_name Schz --outdir out
#
# -----------------------------
# Required installs
# -----------------------------
#   pip install numpy
#   pip install torch --index-url https://download.pytorch.org/whl/cu121
#   pip install matplotlib    (only needed for plots/images)

import os
import math
import json
import time
import random
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# matplotlib is optional unless you want plots/images
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# -----------------------------
# Repro / helpers
# -----------------------------
def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def stratified_split_indices(y: np.ndarray, train_ratio=0.70, val_ratio=0.15, seed=0):
    """Subject-wise stratified split."""
    rng = np.random.default_rng(seed)
    idxs = np.arange(len(y))
    train_idx, val_idx, test_idx = [], [], []
    for cls in np.unique(y):
        cls_idx = idxs[y == cls]
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))
        train_idx.extend(cls_idx[:n_train].tolist())
        val_idx.extend(cls_idx[n_train:n_train + n_val].tolist())
        test_idx.extend(cls_idx[n_train + n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def per_roi_zscore_fit(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit mean/std per ROI (train only). Returns mean/std shaped (1,116,1)."""
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
    return mean, std


def per_roi_zscore_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def subject_snr_proxy(x: np.ndarray) -> float:
    """
    Operational temporal SNR proxy per ROI, aggregated:
      avg_ROI(|mean_t| / std_t)
    Higher => cleaner/easier.
    x: (116,152)
    """
    mu = np.mean(x, axis=1)
    sd = np.std(x, axis=1) + 1e-6
    return float(np.mean(np.abs(mu) / sd))


def minmax_01(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo = float(np.min(v))
    hi = float(np.max(v))
    if hi - lo < eps:
        return np.zeros_like(v, dtype=np.float32)
    return ((v - lo) / (hi - lo)).astype(np.float32)


# -----------------------------
# Diffusion schedule (DDPM)
# -----------------------------
class DiffusionSchedule:
    def __init__(self, T: int = 200, beta_start: float = 1e-4, beta_end: float = 0.02, device="cpu"):
        self.T = int(T)
        self.device = device

        betas = torch.linspace(beta_start, beta_end, self.T, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

        alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]], dim=0)
        self.alpha_bar_prev = alpha_bar_prev

        posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        self.posterior_var = torch.clamp(posterior_var, min=1e-20)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """x_t = sqrt(alpha_bar_t)x0 + sqrt(1-alpha_bar_t)eps"""
        a = self.sqrt_alpha_bar[t].view(-1, 1, 1, 1)
        b = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1)
        return a * x0 + b * noise

    @torch.no_grad()
    def p_sample(self, model, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """One reverse step using eps-prediction."""
        betas_t = self.betas[t].view(-1, 1, 1, 1)
        alphas_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_bar_t = self.alpha_bar[t].view(-1, 1, 1, 1)
        alpha_bar_prev_t = self.alpha_bar_prev[t].view(-1, 1, 1, 1)

        eps_hat = model(x_t, t, y)

        x0_hat = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_hat) / torch.sqrt(alpha_bar_t)
        x0_hat = torch.clamp(x0_hat, -4.0, 4.0)

        coef1 = torch.sqrt(alpha_bar_prev_t) * betas_t / (1.0 - alpha_bar_t)
        coef2 = torch.sqrt(alphas_t) * (1.0 - alpha_bar_prev_t) / (1.0 - alpha_bar_t)
        mean = coef1 * x0_hat + coef2 * x_t

        var = self.posterior_var[t].view(-1, 1, 1, 1)
        noise = torch.randn_like(x_t)
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        return mean + nonzero * torch.sqrt(var) * noise

    @torch.no_grad()
    def sample(self, model, n: int, shape_hw: Tuple[int, int], y: torch.Tensor) -> torch.Tensor:
        """Generate x0 samples. Returns (n,1,H,W)."""
        H, W = shape_hw
        x = torch.randn(n, 1, H, W, device=self.device)
        for ti in reversed(range(self.T)):
            t = torch.full((n,), ti, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, y)
        return x


# -----------------------------
# Model: time embedding + conditional UNet-ish
# -----------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=t.device, dtype=torch.float32) / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout)

        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Up(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class CondUNet2D(nn.Module):
    """Class-conditional backbone for (B,1,116,152). Conditioning adds class embedding to time embedding."""
    def __init__(self, in_ch=1, base=64, time_dim=128, n_classes=4, dropout=0.0):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.class_emb = nn.Embedding(n_classes, time_dim)

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        self.rb1 = ResidualBlock(base, base, time_dim, dropout)
        self.down1 = Down(base)

        self.rb2 = ResidualBlock(base, base * 2, time_dim, dropout)
        self.down2 = Down(base * 2)

        self.mid1 = ResidualBlock(base * 2, base * 2, time_dim, dropout)
        self.mid2 = ResidualBlock(base * 2, base * 2, time_dim, dropout)

        self.up2 = Up(base * 2)
        self.rb3 = ResidualBlock(base * 2 + base * 2, base, time_dim, dropout)

        self.up1 = Up(base)
        self.rb4 = ResidualBlock(base + base, base, time_dim, dropout)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t) + self.class_emb(y)

        h0 = self.in_conv(x)
        h1 = self.rb1(h0, t_emb)
        d1 = self.down1(h1)

        h2 = self.rb2(d1, t_emb)
        d2 = self.down2(h2)

        m = self.mid1(d2, t_emb)
        m = self.mid2(m, t_emb)

        u2 = self.up2(m)
        u2 = torch.cat([u2, h2], dim=1)
        u2 = self.rb3(u2, t_emb)

        u1 = self.up1(u2)
        u1 = torch.cat([u1, h1], dim=1)
        u1 = self.rb4(u1, t_emb)

        out = self.out_conv(F.silu(self.out_norm(u1)))
        return out


# -----------------------------
# EMA helper
# -----------------------------
class EMA:
    def __init__(self, model: nn.Module, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k in self.shadow:
            self.shadow[k].mul_(self.decay).add_(msd[k].detach(), alpha=(1.0 - self.decay))

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


# -----------------------------
# PDF subject-difficulty components
# -----------------------------
class SmallConvAE(nn.Module):
    """Tiny convolutional autoencoder for (B,1,116,152) -> recon."""
    def __init__(self, ch=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 4, stride=2, padding=1), nn.SiLU(),     # /2
            nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1), nn.SiLU(),  # /4
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(ch, 1, 3, padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z)


class SmallClassifier(nn.Module):
    """Light baseline classifier: conv -> GAP -> logits."""
    def __init__(self, n_classes=4, ch=32):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(ch * 2, ch * 2, 3, padding=1), nn.SiLU(),
        )
        self.head = nn.Linear(ch * 2, n_classes)

    def forward(self, x):
        h = self.feat(x)
        h = h.mean(dim=(2, 3))
        return self.head(h)


@torch.no_grad()
def entropy_from_logits(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = torch.softmax(logits, dim=-1)
    return -(p * torch.log(p + eps)).sum(dim=-1)  # (B,)


def train_autoencoder_recon_errors(
    X_tr: np.ndarray, device: str, epochs: int, batch_size: int, lr: float, seed: int
) -> np.ndarray:
    """Train AE and return per-subject recon MSE (lower => easier)."""
    seed_all(seed)
    ae = SmallConvAE(ch=32).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    ae.train()

    N = X_tr.shape[0]
    idx = np.arange(N)

    for ep in range(epochs):
        np.random.shuffle(idx)
        losses = []
        for i in range(0, N, batch_size):
            b = idx[i:i + batch_size]
            xb = torch.from_numpy(X_tr[b]).to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            recon = ae(xb)
            loss = F.mse_loss(recon, xb, reduction="mean")
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"[AE] epoch {ep+1}/{epochs} recon_mse {float(np.mean(losses)):.6f}")

    ae.eval()
    recon_err = np.zeros((N,), dtype=np.float32)
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(X_tr[i:i + batch_size]).to(device).unsqueeze(1)
        recon = ae(xb)
        per = F.mse_loss(recon, xb, reduction="none").mean(dim=(1, 2, 3))
        recon_err[i:i + batch_size] = per.detach().cpu().numpy().astype(np.float32)
    return recon_err


def train_classifier_entropy(
    X_tr: np.ndarray, y_tr: np.ndarray, device: str, epochs: int, batch_size: int, lr: float, seed: int
) -> np.ndarray:
    """Train baseline classifier and return per-subject prediction entropy (lower => easier)."""
    seed_all(seed)
    clf = SmallClassifier(n_classes=4, ch=32).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    clf.train()

    N = X_tr.shape[0]
    idx = np.arange(N)

    for ep in range(epochs):
        np.random.shuffle(idx)
        losses, accs = [], []
        for i in range(0, N, batch_size):
            b = idx[i:i + batch_size]
            xb = torch.from_numpy(X_tr[b]).to(device).unsqueeze(1)
            yb = torch.from_numpy(y_tr[b]).long().to(device)
            opt.zero_grad(set_to_none=True)
            logits = clf(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            accs.append((logits.argmax(dim=-1) == yb).float().mean().item())
        print(f"[CLF] epoch {ep+1}/{epochs} ce {float(np.mean(losses)):.6f} acc {float(np.mean(accs)):.3f}")

    clf.eval()
    ent = np.zeros((N,), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            xb = torch.from_numpy(X_tr[i:i + batch_size]).to(device).unsqueeze(1)
            logits = clf(xb)
            e = entropy_from_logits(logits)
            ent[i:i + batch_size] = e.cpu().numpy().astype(np.float32)
    return ent


def compute_subject_difficulty_scores_pdf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    device: str,
    use_ae: bool,
    use_clf: bool,
    ae_epochs: int,
    clf_epochs: int,
    aux_batch: int,
    aux_lr: float,
    seed: int,
    w_snr: float,
    w_ae: float,
    w_ent: float,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Returns:
      subject_score (higher => easier)
      components dict for logging
    """
    snr = np.array([subject_snr_proxy(x) for x in X_tr], dtype=np.float32)

    ae_err = None
    if use_ae:
        ae_err = train_autoencoder_recon_errors(
            X_tr, device=device, epochs=ae_epochs, batch_size=aux_batch, lr=aux_lr, seed=seed
        )

    ent = None
    if use_clf:
        ent = train_classifier_entropy(
            X_tr, y_tr, device=device, epochs=clf_epochs, batch_size=aux_batch, lr=aux_lr, seed=seed
        )

    snr_easy = minmax_01(snr)                           # higher => easier
    ae_easy = (1.0 - minmax_01(ae_err)) if ae_err is not None else np.zeros_like(snr_easy)
    ent_easy = (1.0 - minmax_01(ent)) if ent is not None else np.zeros_like(snr_easy)

    score = (w_snr * snr_easy) + (w_ae * ae_easy) + (w_ent * ent_easy)
    score = score.astype(np.float32)

    comps = {
        "snr": snr,
        "snr_easy": snr_easy,
        "ae_err": ae_err if ae_err is not None else np.array([], dtype=np.float32),
        "ae_easy": ae_easy,
        "ent": ent if ent is not None else np.array([], dtype=np.float32),
        "ent_easy": ent_easy,
        "score": score,
    }
    return score, comps


# -----------------------------
# Curriculum scheduler (PDF product form)
#   P_k(i,t) ∝ w_data,k(i) * w_time,k(t)
# -----------------------------
@dataclass
class CurriculumConfig:
    K: int = 4
    subject_fracs: Tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.00)
    t_windows: Tuple[Tuple[float, float], ...] = (
        (0.75, 1.00),  # stage1: high-noise only
        (0.50, 1.00),  # stage2: high->mid
        (0.00, 1.00),  # stage3: full
        (0.00, 1.00),  # stage4: full (low-noise emphasized by weighting)
    )
    diff_band_stage: Tuple[int, int, int, int] = (0, 1, 2, 2)  # 0 easy-only, 1 easy+med, 2 all
    epoch_boundaries: Optional[Tuple[int, int, int]] = None


class CurriculumScheduler:
    def __init__(self, T: int, subject_scores_easy_high: np.ndarray, cfg: CurriculumConfig, device: str):
        self.T = int(T)
        self.cfg = cfg
        self.device = device

        order = np.argsort(-subject_scores_easy_high)  # easier first
        self.subject_rank = order

        self.ema_loss_t = torch.full((self.T,), 1.0, device=device)
        self.ema_beta = 0.99

    def stage_from_epoch(self, epoch: int, total_epochs: int) -> int:
        if self.cfg.epoch_boundaries is None:
            b1 = total_epochs // 4
            b2 = total_epochs // 2
            b3 = (3 * total_epochs) // 4
        else:
            b1, b2, b3 = self.cfg.epoch_boundaries

        if epoch < b1:
            return 1
        if epoch < b2:
            return 2
        if epoch < b3:
            return 3
        return 4

    def w_data_k(self, stage: int) -> np.ndarray:
        frac = self.cfg.subject_fracs[stage - 1]
        n = max(1, int(round(frac * len(self.subject_rank))))
        allowed = self.subject_rank[:n]
        w = np.zeros((len(self.subject_rank),), dtype=np.float32)
        w[allowed] = 1.0
        s = float(w.sum())
        if s <= 0:
            w[:] = 1.0 / len(w)
        else:
            w /= s
        return w

    @torch.no_grad()
    def update_timestep_losses(self, t: torch.Tensor, per_sample_loss: torch.Tensor):
        for ti in torch.unique(t):
            mask = (t == ti)
            v = per_sample_loss[mask].mean()
            self.ema_loss_t[ti] = self.ema_beta * self.ema_loss_t[ti] + (1.0 - self.ema_beta) * v

    @torch.no_grad()
    def difficulty_bands(self):
        v = self.ema_loss_t
        q1 = torch.quantile(v, 0.33)
        q2 = torch.quantile(v, 0.66)
        easy = v <= q1
        med = (v > q1) & (v <= q2)
        hard = v > q2
        return easy, med, hard

    def w_time_k(self, stage: int) -> torch.Tensor:
        tmin_f, tmax_f = self.cfg.t_windows[stage - 1]
        tmin = int(math.floor(tmin_f * self.T))
        tmax = int(math.ceil(tmax_f * self.T))
        tmin = max(0, min(self.T - 1, tmin))
        tmax = max(tmin + 1, min(self.T, tmax))

        tt = torch.arange(self.T, device=self.device).float()
        w = torch.zeros((self.T,), device=self.device)

        # Emphasis profile
        if stage == 1:
            base = (tt / (self.T - 1)).clamp(0, 1)              # emphasize high t
        elif stage == 2:
            base = torch.sqrt((tt / (self.T - 1)).clamp(0, 1))  # mild high preference
        elif stage == 3:
            center = 0.5 * (self.T - 1)
            base = torch.exp(-0.5 * ((tt - center) / (0.22 * self.T)) ** 2)  # mid bump
        else:
            base = torch.sqrt((1.0 - tt / (self.T - 1)).clamp(0, 1))         # emphasize low t

        w[tmin:tmax] = base[tmin:tmax] + 1e-6

        # difficulty restriction (C2)
        band_level = self.cfg.diff_band_stage[stage - 1]
        easy, med, hard = self.difficulty_bands()
        if band_level == 0:
            mask = easy
        elif band_level == 1:
            mask = easy | med
        else:
            mask = easy | med | hard
        w = w * mask.float()

        if torch.sum(w) <= 0:
            w[tmin:tmax] = 1.0

        return w / torch.sum(w)

    def sample_subject_indices(self, stage: int, batch_size: int, class_balance: bool, y_tr: np.ndarray, n_classes: int) -> np.ndarray:
        w = self.w_data_k(stage)
        allowed = np.where(w > 0)[0]

        if not class_balance:
            return np.random.choice(allowed, size=batch_size, replace=True).astype(np.int64)

        by_class: Dict[int, np.ndarray] = {}
        for c in range(n_classes):
            by_class[c] = allowed[y_tr[allowed] == c]

        per = batch_size // n_classes
        rem = batch_size - per * n_classes
        batch = []
        classes = list(range(n_classes))
        random.shuffle(classes)
        for ci, c in enumerate(classes):
            k = per + (1 if ci < rem else 0)
            pool = by_class.get(c, np.array([], dtype=np.int64))
            if len(pool) == 0:
                pool = allowed
            pick = np.random.choice(pool, size=k, replace=True)
            batch.extend(pick.tolist())
        np.random.shuffle(batch)
        return np.array(batch, dtype=np.int64)

    def sample_timesteps(self, stage: int, batch_size: int) -> torch.Tensor:
        probs = self.w_time_k(stage)
        return torch.multinomial(probs, num_samples=batch_size, replacement=True).long()


# -----------------------------
# Data loading
# -----------------------------
def load_group(path: str, label: int) -> Tuple[np.ndarray, np.ndarray]:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    X = np.load(path)
    if X.ndim != 3:
        raise ValueError(f"Expected {path} to have shape (N,116,152). Got {X.shape}")
    y = np.full((X.shape[0],), label, dtype=np.int64)
    return X.astype(np.float32), y


def load_all(health: str, schz: str, adhd: str, bd: str) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    Xh, yh = load_group(health, 0)
    Xs, ys = load_group(schz, 1)
    Xa, ya = load_group(adhd, 2)
    Xb, yb = load_group(bd, 3)
    X = np.concatenate([Xh, Xs, Xa, Xb], axis=0)
    y = np.concatenate([yh, ys, ya, yb], axis=0)
    id2name = {0: "Healthy", 1: "Schz", 2: "ADHD", 3: "BD"}
    return X, y, id2name


# -----------------------------
# Eval
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, diff: DiffusionSchedule, X: np.ndarray, y: np.ndarray,
             device: str, batch_size: int = 64) -> float:
    """Validation: uniform timestep MSE(eps_hat, eps)."""
    model.eval()
    n = len(y)
    losses: List[float] = []
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device).unsqueeze(1)
        yb = torch.from_numpy(y[i:i + batch_size]).long().to(device)
        B = xb.shape[0]
        t = torch.randint(0, diff.T, (B,), device=device)
        eps = torch.randn_like(xb)
        xt = diff.q_sample(xb, t, eps)
        eps_hat = model(xt, t, yb)
        losses.append(F.mse_loss(eps_hat, eps, reduction="mean").item())
    return float(np.mean(losses))


# -----------------------------
# Plotting: curves + images
# -----------------------------
def save_training_curves(outdir: str, history: Dict[str, List[float]]):
    """
    Saves:
      - out/training_history.json
      - out/training_curve.png
    """
    ensure_dir(outdir)
    hist_path = os.path.join(outdir, "training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if plt is None:
        print("Warning: matplotlib not installed -> skipping training_curve.png (install: pip install matplotlib)")
        print("Saved:", hist_path)
        return

    epochs = history["epoch"]
    train_mse = history["train_mse"]
    val_mse = history["val_mse"]
    stages = history.get("stage", None)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_mse, label="Train MSE")
    plt.plot(epochs, val_mse, label="Val MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Training Curves")
    plt.legend()
    plt.grid(True, alpha=0.25)

    if stages is not None and len(stages) == len(epochs):
        for i in range(1, len(stages)):
            if stages[i] != stages[i - 1]:
                plt.axvline(epochs[i], linestyle="--", alpha=0.35)

    out_png = os.path.join(outdir, "training_curve.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()

    print("Saved:", hist_path)
    print("Saved:", out_png)


def _save_heatmap_grid(samples: np.ndarray, titles: List[str], out_png: str, ncols: int = 4):
    """
    samples: (N,116,152)
    titles:  list length N
    Saves a grid heatmap PNG.
    """
    if plt is None:
        raise RuntimeError("matplotlib is not installed. Run: pip install matplotlib")

    N = samples.shape[0]
    ncols = max(1, int(ncols))
    nrows = int(math.ceil(N / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows), squeeze=False)

    vmin = float(np.percentile(samples, 2))
    vmax = float(np.percentile(samples, 98))
    if abs(vmax - vmin) < 1e-8:
        vmin, vmax = float(samples.min()), float(samples.max())

    last_im = None
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        ax = axes[r][c]
        if i < N:
            last_im = ax.imshow(samples[i], aspect="auto", vmin=vmin, vmax=vmax)
            ax.set_title(titles[i], fontsize=10)
            ax.set_xlabel("Time")
            ax.set_ylabel("ROI")
        else:
            ax.axis("off")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.85)
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


@torch.no_grad()
def make_images_after_training(ckpt_path: str, device: str, outdir: str, n_per_class: int = 2):
    """
    Load best checkpoint, generate samples, and save PNG grid + NPY.
    """
    ensure_dir(outdir)
    if plt is None:
        raise RuntimeError("matplotlib is not installed. Run: pip install matplotlib")

    # ✅ IMPORTANT FIX for new PyTorch: allow non-weight objects in ckpt
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    ckpt_args = ckpt.get("args", {})
    id2name = ckpt.get("id2name", {0: "Healthy", 1: "Schz", 2: "ADHD", 3: "BD"})

    base = int(ckpt_args.get("base", 64))
    time_dim = int(ckpt_args.get("time_dim", 128))
    dropout = float(ckpt_args.get("dropout", 0.0))
    T = int(ckpt_args.get("T", 200))
    beta_start = float(ckpt_args.get("beta_start", 1e-4))
    beta_end = float(ckpt_args.get("beta_end", 0.02))

    model = CondUNet2D(in_ch=1, base=base, time_dim=time_dim, n_classes=4, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    diff = DiffusionSchedule(T=T, beta_start=beta_start, beta_end=beta_end, device=device)

    mean = ckpt["mean"]  # (1,116,1)
    std = ckpt["std"]

    all_samples = []
    all_titles = []

    for class_id in [0, 1, 2, 3]:
        y = torch.full((n_per_class,), class_id, device=device, dtype=torch.long)
        x_gen = diff.sample(model, n=n_per_class, shape_hw=(116, 152), y=y)  # (n,1,116,152)
        x_np = x_gen.squeeze(1).cpu().numpy().astype(np.float32)             # (n,116,152)
        x_inv = x_np * std + mean                                            # back to original scale

        for j in range(n_per_class):
            all_samples.append(x_inv[j])
            all_titles.append(f"{id2name[class_id]} #{j+1}")

    all_samples = np.stack(all_samples, axis=0)  # (4*n_per_class,116,152)

    npy_path = os.path.join(outdir, f"final_samples_grid_{n_per_class}perclass.npy")
    png_path = os.path.join(outdir, f"final_samples_grid_{n_per_class}perclass.png")

    np.save(npy_path, all_samples)
    _save_heatmap_grid(all_samples, all_titles, png_path, ncols=max(4, n_per_class))

    print("Saved image:", png_path)
    print("Saved array:", npy_path)


# -----------------------------
# Train
# -----------------------------
def train(args):
    ensure_dir(args.outdir)
    seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    torch.backends.cudnn.benchmark = (device == "cuda")
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # Load + split
    X, y, id2name = load_all(args.health, args.schz, args.adhd, args.bd)
    N, H, W = X.shape
    if (H, W) != (116, 152):
        raise ValueError(f"Expected 116x152, got {H}x{W}")

    tr_idx, va_idx, te_idx = stratified_split_indices(y, seed=args.seed)
    X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
    X_va_raw, y_va = X[va_idx], y[va_idx]
    X_te_raw, y_te = X[te_idx], y[te_idx]

    # Z-score (train only)
    mean, std = per_roi_zscore_fit(X_tr_raw)
    X_tr = per_roi_zscore_apply(X_tr_raw, mean, std)
    X_va = per_roi_zscore_apply(X_va_raw, mean, std)
    X_te = per_roi_zscore_apply(X_te_raw, mean, std)

    # Subject difficulty score s_data(i) (PDF operational)
    subject_score, comps = compute_subject_difficulty_scores_pdf(
        X_tr=X_tr,
        y_tr=y_tr,
        device=device,
        use_ae=args.use_ae_score,
        use_clf=args.use_clf_entropy,
        ae_epochs=args.ae_epochs,
        clf_epochs=args.clf_epochs,
        aux_batch=args.aux_batch,
        aux_lr=args.aux_lr,
        seed=args.seed,
        w_snr=args.w_snr,
        w_ae=args.w_ae,
        w_ent=args.w_ent,
    )

    # Model + diffusion
    model = CondUNet2D(in_ch=1, base=args.base, time_dim=args.time_dim, n_classes=4, dropout=args.dropout).to(device)
    diff = DiffusionSchedule(T=args.T, beta_start=args.beta_start, beta_end=args.beta_end, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # AMP (Windows-friendly)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda" and args.amp))
    use_autocast = (device == "cuda" and args.amp)

    ema = EMA(model, decay=args.ema_decay) if args.use_ema else None

    # Curriculum (PDF product form)
    cfg = CurriculumConfig()
    cur = CurriculumScheduler(T=diff.T, subject_scores_easy_high=subject_score, cfg=cfg, device=device)

    # Logging meta
    meta = {
        "seed": args.seed,
        "device": device,
        "N_total": int(N),
        "split_sizes": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "class_counts_train": {id2name[i]: int(np.sum(y_tr == i)) for i in range(4)},
        "diffusion": {"T": args.T, "beta_start": args.beta_start, "beta_end": args.beta_end},
        "optim": {"lr": args.lr, "wd": args.wd, "batch_size": args.batch_size},
        "amp": bool(use_autocast),
        "use_ema": bool(args.use_ema),
        "curriculum": {
            "K": cfg.K,
            "subject_fracs": cfg.subject_fracs,
            "t_windows": cfg.t_windows,
            "diff_band_stage": cfg.diff_band_stage,
            "subject_score_components": {
                "use_ae_score": bool(args.use_ae_score),
                "use_clf_entropy": bool(args.use_clf_entropy),
                "w_snr": args.w_snr,
                "w_ae": args.w_ae,
                "w_ent": args.w_ent,
            },
        },
    }
    with open(os.path.join(args.outdir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Save components (debug)
    np.save(os.path.join(args.outdir, "subject_score.npy"), comps["score"])
    np.save(os.path.join(args.outdir, "snr_proxy.npy"), comps["snr"])
    if args.use_ae_score and comps["ae_err"].size > 0:
        np.save(os.path.join(args.outdir, "ae_recon_err.npy"), comps["ae_err"])
    if args.use_clf_entropy and comps["ent"].size > 0:
        np.save(os.path.join(args.outdir, "clf_entropy.npy"), comps["ent"])

    # History for plotting
    history = {"epoch": [], "train_mse": [], "val_mse": [], "stage": []}

    best_val = float("inf")

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        stage = cur.stage_from_epoch(epoch, args.epochs)

        wdata = cur.w_data_k(stage)
        allowed = np.where(wdata > 0)[0]
        steps_per_epoch = max(1, math.ceil(len(allowed) / args.batch_size))

        t0 = time.time()
        epoch_losses = []

        for _ in range(steps_per_epoch):
            batch_idx = cur.sample_subject_indices(
                stage=stage,
                batch_size=args.batch_size,
                class_balance=args.class_balance,
                y_tr=y_tr,
                n_classes=4
            )
            xb = torch.from_numpy(X_tr[batch_idx]).to(device).unsqueeze(1)  # (B,1,116,152)
            yb = torch.from_numpy(y_tr[batch_idx]).long().to(device)

            B = xb.shape[0]
            t = cur.sample_timesteps(stage, B).to(device)
            eps = torch.randn_like(xb)
            xt = diff.q_sample(xb, t, eps)

            opt.zero_grad(set_to_none=True)

            if use_autocast:
                with torch.cuda.amp.autocast():
                    eps_hat = model(xt, t, yb)
                    per_sample = F.mse_loss(eps_hat, eps, reduction="none").mean(dim=(1, 2, 3))
                    loss = per_sample.mean()
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                eps_hat = model(xt, t, yb)
                per_sample = F.mse_loss(eps_hat, eps, reduction="none").mean(dim=(1, 2, 3))
                loss = per_sample.mean()
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            # update C2 stats
            cur.update_timestep_losses(t, per_sample.detach())

            if ema is not None:
                ema.update(model)

            epoch_losses.append(loss.item())

        # Validation (uniform t)
        val_loss = evaluate(model, diff, X_va, y_va, device=device, batch_size=min(128, args.batch_size * 2))
        train_epoch_mse = float(np.mean(epoch_losses))

        # record history
        history["epoch"].append(int(epoch + 1))
        history["train_mse"].append(train_epoch_mse)
        history["val_mse"].append(float(val_loss))
        history["stage"].append(int(stage))

        # Save best checkpoint
        improved = val_loss < best_val
        if improved:
            best_val = val_loss

            save_model = CondUNet2D(in_ch=1, base=args.base, time_dim=args.time_dim, n_classes=4, dropout=args.dropout).to(device)
            save_model.load_state_dict(model.state_dict())
            if ema is not None and args.save_ema:
                ema.copy_to(save_model)

            ckpt = {
                "model_state": save_model.state_dict(),
                "args": vars(args),
                "mean": mean,
                "std": std,
                "best_val": best_val,
                "id2name": id2name,
                "subject_score": subject_score,
                "cfg": {
                    "K": cfg.K,
                    "subject_fracs": cfg.subject_fracs,
                    "t_windows": cfg.t_windows,
                    "diff_band_stage": cfg.diff_band_stage,
                },
            }
            torch.save(ckpt, os.path.join(args.outdir, "clod_fmri.pt"))

        dt = time.time() - t0
        print(
            f"Epoch {epoch+1:03d}/{args.epochs} | stage {stage} | "
            f"train_mse {train_epoch_mse:.6f} | val_mse {val_loss:.6f} | "
            f"best {best_val:.6f} {'*' if improved else ''} | {dt:.1f}s"
        )

    # Save curves (always saves JSON; PNG requires matplotlib)
    save_training_curves(args.outdir, history)

    # Test (best ckpt)
    ckpt_path = os.path.join(args.outdir, "clod_fmri.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)  # ✅ PyTorch fix
    model.load_state_dict(ckpt["model_state"])
    test_loss = evaluate(model, diff, X_te, y_te, device=device, batch_size=min(128, args.batch_size * 2))
    print(f"Test MSE (uniform t): {test_loss:.6f}")

    # Make PNG samples after training (optional)
    if args.make_image_after_train:
        make_images_after_training(
            ckpt_path=ckpt_path,
            device=device,
            outdir=args.outdir,
            n_per_class=args.viz_n_per_class
        )


# -----------------------------
# Sample
# -----------------------------
@torch.no_grad()
def do_sample(args):
    ensure_dir(args.outdir)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)  # ✅ PyTorch fix
    ckpt_args = ckpt.get("args", {})
    id2name = ckpt.get("id2name", {0: "Healthy", 1: "Schz", 2: "ADHD", 3: "BD"})
    name2id = {v: int(k) for k, v in id2name.items()}

    base = int(ckpt_args.get("base", 64))
    time_dim = int(ckpt_args.get("time_dim", 128))
    dropout = float(ckpt_args.get("dropout", 0.0))
    T = int(ckpt_args.get("T", 200))
    beta_start = float(ckpt_args.get("beta_start", 1e-4))
    beta_end = float(ckpt_args.get("beta_end", 0.02))

    model = CondUNet2D(in_ch=1, base=base, time_dim=time_dim, n_classes=4, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    diff = DiffusionSchedule(T=T, beta_start=beta_start, beta_end=beta_end, device=device)

    if args.class_name not in name2id:
        raise ValueError(f"--class_name must be one of: {list(name2id.keys())}")
    class_id = name2id[args.class_name]

    y = torch.full((args.n_samples,), class_id, device=device, dtype=torch.long)
    x_gen = diff.sample(model, n=args.n_samples, shape_hw=(116, 152), y=y)

    mean = ckpt["mean"]  # (1,116,1)
    std = ckpt["std"]
    x_np = x_gen.squeeze(1).cpu().numpy().astype(np.float32)
    x_inv = x_np * std + mean

    out_path = os.path.join(args.outdir, f"samples_{args.class_name}_n{args.n_samples}.npy")
    np.save(out_path, x_inv)
    print("Saved:", out_path)


# -----------------------------
# CLI
# -----------------------------
def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "sample"], default="train")

    # data (default: current directory)
    p.add_argument("--health", type=str, default=os.path.join(os.getcwd(), "health_121.npy"))
    p.add_argument("--schz", type=str, default=os.path.join(os.getcwd(), "schz_27.npy"))
    p.add_argument("--adhd", type=str, default=os.path.join(os.getcwd(), "adhd_40.npy"))
    p.add_argument("--bd", type=str, default=os.path.join(os.getcwd(), "bd_49.npy"))

    # training
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, default="out")

    # model
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.05)

    # diffusion
    p.add_argument("--T", type=int, default=200)
    p.add_argument("--beta_start", type=float, default=1e-4)
    p.add_argument("--beta_end", type=float, default=0.02)

    # speed/stability
    p.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    p.add_argument("--use_ema", action="store_true", help="track EMA weights")
    p.add_argument("--save_ema", action="store_true", help="save EMA weights into best ckpt")
    p.add_argument("--ema_decay", type=float, default=0.999)

    # PDF subject difficulty options
    p.add_argument("--use_ae_score", action="store_true", help="include AE recon error in s_data(i)")
    p.add_argument("--use_clf_entropy", action="store_true", help="include classifier entropy in s_data(i)")
    p.add_argument("--ae_epochs", type=int, default=8)
    p.add_argument("--clf_epochs", type=int, default=8)
    p.add_argument("--aux_batch", type=int, default=64)
    p.add_argument("--aux_lr", type=float, default=3e-4)
    p.add_argument("--w_snr", type=float, default=1.0)
    p.add_argument("--w_ae", type=float, default=1.0)
    p.add_argument("--w_ent", type=float, default=1.0)

    # sampling policy
    p.add_argument("--class_balance", action="store_true", help="approx class balance within allowed pool (optional)")

    # image after training
    p.add_argument("--make_image_after_train", action="store_true", help="save PNG heatmaps after training")
    p.add_argument("--viz_n_per_class", type=int, default=2, help="samples per class for the PNG grid")

    # sampling
    p.add_argument("--ckpt", type=str, default=os.path.join("out", "clod_fmri.pt"))
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--class_name", type=str, default="Healthy", choices=["Healthy", "Schz", "ADHD", "BD"])
    return p


def main():
    args = build_argparser().parse_args()
    ensure_dir(args.outdir)

    if args.mode == "train":
        train(args)
    else:
        do_sample(args)


if __name__ == "__main__":
    main()
#python clod_fmri_train.py --mode train --device cuda --amp --use_ema --save_ema --epochs 60 --batch_size 32 --outdir out --make_image_after_train