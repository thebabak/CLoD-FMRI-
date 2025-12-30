
# augmentationtraining.py
# CLoD-fMRI: Curriculum Learning + DDPM for low-data fMRI matrices (116x152)
# Modes:
#   - train:      train on real data only
#   - train_aug:  generate synthetic samples (from base_ckpt) + train (optionally fine-tune)
#   - sample:     generate samples from a checkpoint
#
# This version is FIXED for older PyTorch AMP:
#   uses torch.cuda.amp.GradScaler and torch.cuda.amp.autocast
#   (NO torch.amp.GradScaler(device_type=...))
#
# Requirements:
#   pip install numpy matplotlib torch
#
# Windows PowerShell example (single line):
# python augmentationtraining.py --mode train --device cuda --amp --use_ema --save_ema --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --epochs 60 --batch_size 32 --outdir out_base --make_image_after_train
#
# Augmented:
# python augmentationtraining.py --mode train_aug --device cuda --amp --use_ema --save_ema --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --base_ckpt out_base\clod_fmri.pt --aug_per_class 80 --aug_finetune --epochs 40 --batch_size 32 --outdir out_aug --make_image_after_train

import os
import math
import json
import time
import random
import argparse
import contextlib
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: str, map_location="cpu"):
    """
    Compatibility loader:
    - Some newer torch versions default to weights_only=True and may error on numpy objects.
    - Some older torch versions don't accept weights_only kwarg.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def stratified_split_indices(y: np.ndarray, train_ratio=0.70, val_ratio=0.15, seed=0):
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
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)  # (1,116,1)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
    return mean, std


def per_roi_zscore_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def subject_snr_proxy(x: np.ndarray) -> float:
    mu = np.mean(x, axis=1)
    sd = np.std(x, axis=1) + 1e-6
    return float(np.mean(np.abs(mu) / sd))


# -----------------------------
# Data loading
# -----------------------------
def load_group(path: str, label: int) -> Tuple[np.ndarray, np.ndarray]:
    path = os.path.expanduser(path)
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    X = np.load(path)
    if X.ndim != 3 or X.shape[1:] != (116, 152):
        raise ValueError(f"Expected {path} shape (N,116,152). Got {X.shape}")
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
        self.posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        self.posterior_log_var_clipped = torch.log(torch.clamp(self.posterior_var, min=1e-20))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alpha_bar[t].view(-1, 1, 1, 1)
        b = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1)
        return a * x0 + b * noise

    @torch.no_grad()
    def p_sample(self, model, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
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
        H, W = shape_hw
        x = torch.randn(n, 1, H, W, device=self.device)
        for ti in reversed(range(self.T)):
            t = torch.full((n,), ti, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, y)
        return x


# -----------------------------
# Model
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

    def forward(self, x):  # noqa
        return self.op(x)


class Up(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):  # noqa
        return self.op(x)


class CondUNet2D(nn.Module):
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

        return self.out_conv(F.silu(self.out_norm(u1)))


# -----------------------------
# EMA
# -----------------------------
class EMA:
    def __init__(self, model: nn.Module, decay=0.999):
        self.decay = float(decay)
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
# Curriculum
# -----------------------------
@dataclass
class CurriculumConfig:
    K: int = 4
    subject_fracs: Tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.00)
    t_windows: Tuple[Tuple[float, float], ...] = (
        (0.75, 1.00),
        (0.50, 1.00),
        (0.00, 1.00),
        (0.00, 0.50),
    )
    diff_band_stage: Tuple[int, int, int, int] = (0, 1, 2, 2)
    epoch_boundaries: Optional[Tuple[int, int, int]] = None


class CurriculumScheduler:
    def __init__(self, T: int, train_indices: np.ndarray, snr_scores: np.ndarray, cfg: CurriculumConfig, device: str):
        self.T = int(T)
        self.cfg = cfg
        self.device = device

        order = np.argsort(-snr_scores)
        self.train_sorted = train_indices[order]
        self.snr_sorted = snr_scores[order]

        self.ema_loss_t = torch.full((self.T,), 1.0, device=device)
        self.ema_beta = 0.99

    def stage_from_epoch(self, epoch: int, total_epochs: int) -> int:
        if self.cfg.epoch_boundaries is not None:
            b1, b2, b3 = self.cfg.epoch_boundaries
        else:
            b1 = total_epochs // 4
            b2 = total_epochs // 2
            b3 = (3 * total_epochs) // 4
        if epoch < b1:
            return 1
        if epoch < b2:
            return 2
        if epoch < b3:
            return 3
        return 4

    def allowed_subjects(self, stage: int) -> np.ndarray:
        frac = self.cfg.subject_fracs[stage - 1]
        n = max(1, int(round(frac * len(self.train_sorted))))
        return self.train_sorted[:n]

    @torch.no_grad()
    def update_timestep_losses(self, t: torch.Tensor, per_sample_loss: torch.Tensor):
        for ti in torch.unique(t):
            mask = (t == ti)
            v = per_sample_loss[mask].mean()
            self.ema_loss_t[ti] = self.ema_beta * self.ema_loss_t[ti] + (1.0 - self.ema_beta) * v

    @torch.no_grad()
    def timestep_difficulty_bands(self):
        v = self.ema_loss_t
        q1 = torch.quantile(v, 0.33)
        q2 = torch.quantile(v, 0.66)
        easy = v <= q1
        med = (v > q1) & (v <= q2)
        hard = v > q2
        return easy, med, hard

    def timestep_distribution(self, stage: int) -> torch.Tensor:
        tmin_f, tmax_f = self.cfg.t_windows[stage - 1]
        tmin = int(math.floor(tmin_f * self.T))
        tmax = int(math.ceil(tmax_f * self.T))
        tmin = max(0, min(self.T - 1, tmin))
        tmax = max(tmin + 1, min(self.T, tmax))

        w = torch.zeros((self.T,), device=self.device)
        tt = torch.arange(self.T, device=self.device).float()

        if stage == 1:
            base = (tt / (self.T - 1)).clamp(0, 1)
        elif stage == 2:
            base = torch.sqrt((tt / (self.T - 1)).clamp(0, 1))
        elif stage == 3:
            center = 0.5 * (self.T - 1)
            base = torch.exp(-0.5 * ((tt - center) / (0.22 * self.T)) ** 2)
        else:
            base = torch.sqrt((1.0 - tt / (self.T - 1)).clamp(0, 1))

        w[tmin:tmax] = base[tmin:tmax] + 1e-6

        band_level = self.cfg.diff_band_stage[stage - 1]
        easy, med, hard = self.timestep_difficulty_bands()
        if band_level == 0:
            mask = easy
        elif band_level == 1:
            mask = easy | med
        else:
            mask = easy | med | hard

        w = w * mask.float()
        if torch.sum(w) <= 0:
            w[tmin:tmax] = 1.0

        w = w / torch.sum(w)
        return w

    def sample_timesteps(self, stage: int, batch_size: int) -> torch.Tensor:
        probs = self.timestep_distribution(stage)
        t = torch.multinomial(probs, num_samples=batch_size, replacement=True)
        return t.long()


def make_class_index_map(indices: np.ndarray, y: np.ndarray) -> Dict[int, np.ndarray]:
    out = {}
    for c in np.unique(y):
        out[int(c)] = indices[y[indices] == c]
    return out


def sample_balanced_subjects(allowed_idx: np.ndarray, y: np.ndarray, batch_size: int, n_classes: int) -> np.ndarray:
    by_class = make_class_index_map(allowed_idx, y)
    per = batch_size // n_classes
    rem = batch_size - per * n_classes
    batch = []
    classes = list(range(n_classes))
    random.shuffle(classes)
    for ci, c in enumerate(classes):
        k = per + (1 if ci < rem else 0)
        pool = by_class.get(c, np.array([], dtype=np.int64))
        if len(pool) == 0:
            pool = allowed_idx
        pick = np.random.choice(pool, size=k, replace=True)
        batch.extend(pick.tolist())
    np.random.shuffle(batch)
    return np.array(batch, dtype=np.int64)


# -----------------------------
# Eval
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, diff: DiffusionSchedule, X: np.ndarray, y: np.ndarray,
             device: str, batch_size: int = 64) -> float:
    model.eval()
    losses = []
    n = len(y)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).to(device).unsqueeze(1)
        yb = torch.from_numpy(y[i:i+batch_size]).long().to(device)
        B = xb.shape[0]
        t = torch.randint(0, diff.T, (B,), device=device)
        eps = torch.randn_like(xb)
        xt = diff.q_sample(xb, t, eps)
        eps_hat = model(xt, t, yb)
        losses.append(F.mse_loss(eps_hat, eps, reduction="mean").item())
    return float(np.mean(losses))


# -----------------------------
# Plotting helpers
# -----------------------------
def save_training_curve(history: Dict[str, List[float]], out_png: str):
    try:
        import matplotlib.pyplot as plt
        tr = history.get("train_mse", [])
        va = history.get("val_mse", [])
        if len(tr) == 0:
            return
        plt.figure()
        plt.plot(range(1, len(tr) + 1), tr, label="train_mse")
        if len(va) == len(tr):
            plt.plot(range(1, len(va) + 1), va, label="val_mse")
        plt.xlabel("epoch")
        plt.ylabel("mse")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
    except Exception:
        pass


def save_samples_grid_png(samples: np.ndarray, out_png: str, title: str = ""):
    """
    samples: (N,116,152) float
    Saves a simple grid image.
    """
    import matplotlib.pyplot as plt

    N = samples.shape[0]
    cols = min(4, N)
    rows = int(math.ceil(N / cols))

    plt.figure(figsize=(cols * 3.2, rows * 2.8))
    for i in range(N):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(samples[i], aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"#{i+1}", fontsize=9)
    if title:
        plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


# -----------------------------
# Synthetic generation
# -----------------------------
@torch.no_grad()
def generate_synthetic_from_ckpt(ckpt_path: str, device: str, n_per_class: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates n_per_class samples for each class using checkpoint model.
    Returns:
      X_syn_raw: (4*n_per_class,116,152) in ORIGINAL scale (inverse z-score using ckpt mean/std)
      y_syn:     (4*n_per_class,)
    """
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})

    base = int(args.get("base", 64))
    time_dim = int(args.get("time_dim", 128))
    dropout = float(args.get("dropout", 0.0))
    T = int(args.get("T", 200))
    beta_start = float(args.get("beta_start", 1e-4))
    beta_end = float(args.get("beta_end", 0.02))

    model = CondUNet2D(in_ch=1, base=base, time_dim=time_dim, n_classes=4, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    diff = DiffusionSchedule(T=T, beta_start=beta_start, beta_end=beta_end, device=device)

    mean = ckpt.get("mean", None)
    std = ckpt.get("std", None)
    if mean is None or std is None:
        raise ValueError("Checkpoint missing mean/std. Re-train base run so it saves mean/std.")

    all_x = []
    all_y = []
    for c in range(4):
        y = torch.full((n_per_class,), c, device=device, dtype=torch.long)
        x_gen = diff.sample(model, n=n_per_class, shape_hw=(116, 152), y=y)  # (n,1,116,152)
        x_np = x_gen.squeeze(1).detach().cpu().numpy().astype(np.float32)     # normalized space of ckpt
        x_raw = x_np * std + mean                                            # inverse z-score to raw
        all_x.append(x_raw)
        all_y.append(np.full((n_per_class,), c, dtype=np.int64))

    X_syn_raw = np.concatenate(all_x, axis=0).astype(np.float32)
    y_syn = np.concatenate(all_y, axis=0).astype(np.int64)
    return X_syn_raw, y_syn


# -----------------------------
# Training (real only)
# -----------------------------
def train(args):
    ensure_dir(args.outdir)
    seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device = "cpu"
    else:
        device = args.device

    torch.backends.cudnn.benchmark = (device == "cuda")
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    print("Starting TRAIN (real-only)")
    print("Device:", device)

    X, y, id2name = load_all(args.health, args.schz, args.adhd, args.bd)
    tr_idx, va_idx, te_idx = stratified_split_indices(y, seed=args.seed)
    X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
    X_va_raw, y_va = X[va_idx], y[va_idx]
    X_te_raw, y_te = X[te_idx], y[te_idx]

    mean, std = per_roi_zscore_fit(X_tr_raw)
    X_tr = per_roi_zscore_apply(X_tr_raw, mean, std)
    X_va = per_roi_zscore_apply(X_va_raw, mean, std)
    X_te = per_roi_zscore_apply(X_te_raw, mean, std)

    snr_scores = np.array([subject_snr_proxy(x) for x in X_tr], dtype=np.float32)

    model = CondUNet2D(in_ch=1, base=args.base, time_dim=args.time_dim, n_classes=4, dropout=args.dropout).to(device)
    diff = DiffusionSchedule(T=args.T, beta_start=args.beta_start, beta_end=args.beta_end, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # ----- FIXED AMP (older torch compatible) -----
    use_amp = (device == "cuda" and args.amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    autocast_ctx = (torch.cuda.amp.autocast if use_amp else contextlib.nullcontext)
    ema = EMA(model, decay=args.ema_decay) if args.use_ema else None

    cfg = CurriculumConfig()
    cur = CurriculumScheduler(
        T=diff.T,
        train_indices=np.arange(len(y_tr)),
        snr_scores=snr_scores,
        cfg=cfg,
        device=device
    )

    meta = {
        "mode": "train",
        "seed": args.seed,
        "device": device,
        "split_sizes": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "T": args.T, "lr": args.lr, "batch_size": args.batch_size,
        "amp": bool(use_amp),
        "use_ema": bool(args.use_ema),
        "base": args.base, "time_dim": args.time_dim, "dropout": args.dropout,
        "beta_start": args.beta_start, "beta_end": args.beta_end,
    }
    save_json(meta, os.path.join(args.outdir, "run_meta.json"))

    history = {"train_mse": [], "val_mse": []}

    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        stage = cur.stage_from_epoch(epoch, args.epochs)

        allowed = cur.allowed_subjects(stage)
        steps_per_epoch = max(1, math.ceil(len(allowed) / args.batch_size))

        t0 = time.time()
        epoch_losses = []

        for _ in range(steps_per_epoch):
            batch_idx = sample_balanced_subjects(allowed, y_tr, args.batch_size, n_classes=4)
            xb = torch.from_numpy(X_tr[batch_idx]).to(device).unsqueeze(1)
            yb = torch.from_numpy(y_tr[batch_idx]).long().to(device)

            B = xb.shape[0]
            t = cur.sample_timesteps(stage, B)
            eps = torch.randn_like(xb)
            xt = diff.q_sample(xb, t, eps)

            opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                eps_hat = model(xt, t, yb)
                per_sample = F.mse_loss(eps_hat, eps, reduction="none").mean(dim=(1, 2, 3))
                loss = per_sample.mean()

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()

            cur.update_timestep_losses(t, per_sample.detach())
            if ema is not None:
                ema.update(model)

            epoch_losses.append(loss.item())

        val_loss = evaluate(model, diff, X_va, y_va, device=device, batch_size=min(128, args.batch_size * 2))

        history["train_mse"].append(float(np.mean(epoch_losses)))
        history["val_mse"].append(float(val_loss))
        save_json(history, os.path.join(args.outdir, "training_history.json"))
        save_training_curve(history, os.path.join(args.outdir, "training_curve.png"))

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
                "best_val": float(best_val),
                "id2name": {int(k): v for k, v in {0: "Healthy", 1: "Schz", 2: "ADHD", 3: "BD"}.items()},
            }
            torch.save(ckpt, os.path.join(args.outdir, "clod_fmri.pt"))

        dt = time.time() - t0
        print(
            f"Epoch {epoch+1:03d}/{args.epochs} | stage {stage} | "
            f"train_mse {history['train_mse'][-1]:.6f} | val_mse {val_loss:.6f} | "
            f"best {best_val:.6f} {'*' if improved else ''} | {dt:.1f}s"
        )

    # test
    ckpt_path = os.path.join(args.outdir, "clod_fmri.pt")
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss = evaluate(model, diff, X_te, y_te, device=device, batch_size=min(128, args.batch_size * 2))
    print(f"Test MSE (uniform t): {test_loss:.6f}")

    if args.make_image_after_train:
        make_final_images(args, ckpt_path, device=device, tag="final")


# -----------------------------
# Training (augmented)
# -----------------------------
def train_aug(args):
    ensure_dir(args.outdir)
    seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device = "cpu"
    else:
        device = args.device

    torch.backends.cudnn.benchmark = (device == "cuda")
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    print("Starting TRAIN_AUG (real + synthetic)")
    print("Device:", device)

    # Load real data + split
    X, y, id2name = load_all(args.health, args.schz, args.adhd, args.bd)
    tr_idx, va_idx, te_idx = stratified_split_indices(y, seed=args.seed)
    X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
    X_va_raw, y_va = X[va_idx], y[va_idx]
    X_te_raw, y_te = X[te_idx], y[te_idx]

    # Fit zscore on REAL train only (important)
    mean, std = per_roi_zscore_fit(X_tr_raw)
    X_tr = per_roi_zscore_apply(X_tr_raw, mean, std)
    X_va = per_roi_zscore_apply(X_va_raw, mean, std)
    X_te = per_roi_zscore_apply(X_te_raw, mean, std)

    # Generate synthetic raw samples from base_ckpt
    if not os.path.exists(args.base_ckpt):
        raise FileNotFoundError(f"--base_ckpt not found: {args.base_ckpt}")

    print("Generating synthetic data from:", args.base_ckpt)
    X_syn_raw, y_syn = generate_synthetic_from_ckpt(args.base_ckpt, device=device, n_per_class=args.aug_per_class)
    print("Synthetic:", X_syn_raw.shape, y_syn.shape)

    # Re-normalize synthetic to CURRENT train stats
    X_syn = per_roi_zscore_apply(X_syn_raw, mean, std)

    # Create augmented train set
    X_tr_aug = np.concatenate([X_tr, X_syn], axis=0).astype(np.float32)
    y_tr_aug = np.concatenate([y_tr, y_syn], axis=0).astype(np.int64)

    print(f"Train (real): {X_tr.shape} -> Train (aug): {X_tr_aug.shape}")

    if args.aug_save_npy:
        np.save(os.path.join(args.outdir, "train_aug_X.npy"), X_tr_aug)
        np.save(os.path.join(args.outdir, "train_aug_y.npy"), y_tr_aug)
        print("Saved augmented npy files in:", args.outdir)

    # Difficulty scores on augmented train (SNR proxy)
    snr_scores = np.array([subject_snr_proxy(x) for x in X_tr_aug], dtype=np.float32)

    # Build model/diff
    model = CondUNet2D(in_ch=1, base=args.base, time_dim=args.time_dim, n_classes=4, dropout=args.dropout).to(device)
    diff = DiffusionSchedule(T=args.T, beta_start=args.beta_start, beta_end=args.beta_end, device=device)

    # Optionally load base weights for fine-tuning
    if args.aug_finetune:
        base_ckpt = safe_torch_load(args.base_ckpt, map_location=device)
        model.load_state_dict(base_ckpt["model_state"], strict=True)
        print("Loaded base_ckpt weights for fine-tuning.")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # ----- FIXED AMP (older torch compatible) -----
    use_amp = (device == "cuda" and args.amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    autocast_ctx = (torch.cuda.amp.autocast if use_amp else contextlib.nullcontext)

    ema = EMA(model, decay=args.ema_decay) if args.use_ema else None

    cfg = CurriculumConfig()
    cur = CurriculumScheduler(
        T=diff.T,
        train_indices=np.arange(len(y_tr_aug)),
        snr_scores=snr_scores,
        cfg=cfg,
        device=device
    )

    meta = {
        "mode": "train_aug",
        "seed": args.seed,
        "device": device,
        "split_sizes": {"train_real": int(len(y_tr)), "train_aug": int(len(y_tr_aug)), "val": int(len(y_va)), "test": int(len(y_te))},
        "aug_per_class": int(args.aug_per_class),
        "base_ckpt": str(args.base_ckpt),
        "aug_finetune": bool(args.aug_finetune),
        "T": args.T, "lr": args.lr, "batch_size": args.batch_size,
        "amp": bool(use_amp),
        "use_ema": bool(args.use_ema),
        "base": args.base, "time_dim": args.time_dim, "dropout": args.dropout,
        "beta_start": args.beta_start, "beta_end": args.beta_end,
    }
    save_json(meta, os.path.join(args.outdir, "run_meta.json"))

    history = {"train_mse": [], "val_mse": []}
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        stage = cur.stage_from_epoch(epoch, args.epochs)

        allowed = cur.allowed_subjects(stage)
        steps_per_epoch = max(1, math.ceil(len(allowed) / args.batch_size))

        t0 = time.time()
        epoch_losses = []

        for _ in range(steps_per_epoch):
            batch_idx = sample_balanced_subjects(allowed, y_tr_aug, args.batch_size, n_classes=4)
            xb = torch.from_numpy(X_tr_aug[batch_idx]).to(device).unsqueeze(1)
            yb = torch.from_numpy(y_tr_aug[batch_idx]).long().to(device)

            B = xb.shape[0]
            t = cur.sample_timesteps(stage, B)
            eps = torch.randn_like(xb)
            xt = diff.q_sample(xb, t, eps)

            opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                eps_hat = model(xt, t, yb)
                per_sample = F.mse_loss(eps_hat, eps, reduction="none").mean(dim=(1, 2, 3))
                loss = per_sample.mean()

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()

            cur.update_timestep_losses(t, per_sample.detach())
            if ema is not None:
                ema.update(model)

            epoch_losses.append(loss.item())

        val_loss = evaluate(model, diff, X_va, y_va, device=device, batch_size=min(128, args.batch_size * 2))

        history["train_mse"].append(float(np.mean(epoch_losses)))
        history["val_mse"].append(float(val_loss))
        save_json(history, os.path.join(args.outdir, "training_history.json"))
        save_training_curve(history, os.path.join(args.outdir, "training_curve.png"))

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
                "best_val": float(best_val),
                "id2name": {0: "Healthy", 1: "Schz", 2: "ADHD", 3: "BD"},
            }
            torch.save(ckpt, os.path.join(args.outdir, "clod_fmri.pt"))

        dt = time.time() - t0
        print(
            f"[AUG] Epoch {epoch+1:03d}/{args.epochs} | stage {stage} | "
            f"train_mse {history['train_mse'][-1]:.6f} | val_mse {val_loss:.6f} | "
            f"best {best_val:.6f} {'*' if improved else ''} | {dt:.1f}s"
        )

    ckpt_path = os.path.join(args.outdir, "clod_fmri.pt")
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss = evaluate(model, diff, X_te, y_te, device=device, batch_size=min(128, args.batch_size * 2))
    print(f"[AUG] Test MSE (uniform t): {test_loss:.6f}")

    if args.make_image_after_train:
        make_final_images(args, ckpt_path, device=device, tag="final")


# -----------------------------
# Sampling
# -----------------------------
@torch.no_grad()
def do_sample(args):
    ensure_dir(args.outdir)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device = "cpu"
    else:
        device = args.device

    ckpt = safe_torch_load(args.ckpt, map_location=device)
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

    class_id = name2id.get(args.class_name, None)
    if class_id is None:
        raise ValueError(f"--class_name must be one of: {list(name2id.keys())}")

    y = torch.full((args.n_samples,), class_id, device=device, dtype=torch.long)
    x_gen = diff.sample(model, n=args.n_samples, shape_hw=(116, 152), y=y)  # (n,1,116,152)

    mean = ckpt["mean"]
    std = ckpt["std"]
    x_np = x_gen.squeeze(1).cpu().numpy().astype(np.float32)  # normalized
    x_inv = x_np * std + mean  # raw scale

    out_npy = os.path.join(args.outdir, f"samples_{args.class_name}_n{args.n_samples}.npy")
    np.save(out_npy, x_inv)
    print("Saved:", out_npy)

    if args.save_sample_png:
        out_png = os.path.join(args.outdir, f"samples_{args.class_name}_n{args.n_samples}.png")
        save_samples_grid_png(x_inv, out_png, title=f"{args.class_name} samples")
        print("Saved:", out_png)


def make_final_images(args, ckpt_path: str, device: str, tag: str = "final"):
    """
    After training: generate viz_n_per_class samples per class, save .npy + .png grid
    """
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    ckpt_args = ckpt.get("args", {})

    base = int(ckpt_args.get("base", args.base))
    time_dim = int(ckpt_args.get("time_dim", args.time_dim))
    dropout = float(ckpt_args.get("dropout", args.dropout))
    T = int(ckpt_args.get("T", args.T))
    beta_start = float(ckpt_args.get("beta_start", args.beta_start))
    beta_end = float(ckpt_args.get("beta_end", args.beta_end))

    model = CondUNet2D(in_ch=1, base=base, time_dim=time_dim, n_classes=4, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    diff = DiffusionSchedule(T=T, beta_start=beta_start, beta_end=beta_end, device=device)

    mean = ckpt["mean"]
    std = ckpt["std"]

    n = int(args.viz_n_per_class)
    all_samples = []
    for c in range(4):
        y = torch.full((n,), c, device=device, dtype=torch.long)
        x = diff.sample(model, n=n, shape_hw=(116, 152), y=y).squeeze(1).cpu().numpy().astype(np.float32)
        x_raw = x * std + mean
        all_samples.append(x_raw)

    grid = np.concatenate(all_samples, axis=0).astype(np.float32)  # (4n,116,152)

    out_npy = os.path.join(args.outdir, f"{tag}_samples_grid_{n}perclass.npy")
    np.save(out_npy, grid)

    out_png = os.path.join(args.outdir, f"{tag}_samples_grid_{n}perclass.png")
    save_samples_grid_png(grid, out_png, title=f"{tag} samples ({n}/class)")

    print("Saved:", out_npy)
    print("Saved:", out_png)


# -----------------------------
# CLI
# -----------------------------
def build_argparser():
    p = argparse.ArgumentParser()

    p.add_argument("--mode", choices=["train", "train_aug", "sample"], default="train")

    # data
    p.add_argument("--health", type=str, default=os.path.join(os.getcwd(), "health_121.npy"))
    p.add_argument("--schz", type=str, default=os.path.join(os.getcwd(), "schz_27.npy"))
    p.add_argument("--adhd", type=str, default=os.path.join(os.getcwd(), "adhd_40.npy"))
    p.add_argument("--bd", type=str, default=os.path.join(os.getcwd(), "bd_49.npy"))

    # device/training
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

    # amp/ema
    p.add_argument("--amp", action="store_true")
    p.add_argument("--use_ema", action="store_true")
    p.add_argument("--save_ema", action="store_true")
    p.add_argument("--ema_decay", type=float, default=0.999)

    # post-training viz
    p.add_argument("--make_image_after_train", action="store_true")
    p.add_argument("--viz_n_per_class", type=int, default=2)

    # augmentation
    p.add_argument("--base_ckpt", type=str, default=os.path.join("out_base", "clod_fmri.pt"))
    p.add_argument("--aug_per_class", type=int, default=80)
    p.add_argument("--aug_finetune", action="store_true")
    p.add_argument("--aug_save_npy", action="store_true")

    # sampling
    p.add_argument("--ckpt", type=str, default=os.path.join("out", "clod_fmri.pt"))
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--class_name", type=str, default="Healthy", choices=["Healthy", "Schz", "ADHD", "BD"])
    p.add_argument("--save_sample_png", action="store_true")

    return p


def main():
    args = build_argparser().parse_args()
    ensure_dir(args.outdir)

    if args.mode == "train":
        train(args)
    elif args.mode == "train_aug":
        train_aug(args)
    else:
        do_sample(args)


if __name__ == "__main__":
    main()

#python augmentationtraining.py --mode train --device cuda --amp --use_ema --save_ema --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --epochs 60 --batch_size 32 --outdir out_base
#inkararo bokon
'''

  1-  python augmentationtraining.py --mode train_aug --device cuda --amp --use_ema --save_ema `
  --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy `
  --base_ckpt "out_base\clod_fmri.pt" --aug_per_class 80 --aug_finetune `
  --epochs 40 --batch_size 32 --outdir out_aug --make_image_after_train

  2- python compare_runs.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --device cuda
1) Real-only training
python augmentationtraining.py --mode train --device cuda --amp --use_ema --save_ema --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --epochs 60 --batch_size 32 --outdir out_base --make_image_after_train

2) Augmented training (generate + fine-tune)
python augmentationtraining.py --mode train_aug --device cuda --amp --use_ema --save_ema --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --base_ckpt out_base\clod_fmri.pt --aug_per_class 80 --aug_finetune --epochs 40 --batch_size 32 --outdir out_aug --make_image_after_train

3) Sampling
python augmentationtraining.py --mode sample --device cuda --ckpt out_aug\clod_fmri.pt --n_samples 8 --class_name Schz --outdir out_aug --save_sample_png

'''