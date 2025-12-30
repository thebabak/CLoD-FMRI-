# =========================================================
# augmentationtraining.py
# CLoD-FMRI: Curriculum Learning for Low-Data fMRI Diffusion
# BASE (real-only) and AUG (real + synthetic) training
# Saves ema_loss_t.npy for "EMA loss per timestep" figure
# =========================================================

import os
import json
import math
import time
import random
import argparse
from dataclasses import asdict

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_npy(path: str) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"{path} must be (N,ROI,TLEN). Got {arr.shape}")
    return arr


def stratified_split_indices(n_per_class, seed=0, train_ratio=0.70, val_ratio=0.15):
    """
    Returns dict: {class_id: (train_idx, val_idx, test_idx)} with deterministic shuffling.
    Uses rounded counts but ensures total matches exactly.
    """
    rng = np.random.RandomState(seed)
    splits = {}
    for c, n in enumerate(n_per_class):
        idx = np.arange(n)
        rng.shuffle(idx)

        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val

        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]

        assert len(train_idx) + len(val_idx) + len(test_idx) == n
        splits[c] = (train_idx, val_idx, test_idx)
    return splits


def compute_roi_standardizer(train_x: np.ndarray, eps: float = 1e-6):
    """
    train_x: (N, ROI, TLEN)
    returns (mu_roi, std_roi) both (ROI,)
    """
    mu = train_x.mean(axis=(0, 2))
    std = train_x.std(axis=(0, 2))
    std = np.maximum(std, eps)
    return mu, std


def apply_roi_standardizer(x: np.ndarray, mu: np.ndarray, std: np.ndarray):
    # x: (N,ROI,TLEN)
    return (x - mu[None, :, None]) / std[None, :, None]


def subject_snr_proxy(x: np.ndarray, eps: float = 1e-6) -> float:
    """
    x: (ROI, TLEN)
    SNR proxy: mean_r |mean_t(x_r)| / (std_t(x_r)+eps)
    """
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    return float(np.mean(np.abs(mu) / (sd + eps)))


# -----------------------------
# Dataset
# -----------------------------
class RoiTimeDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, snr: np.ndarray | None = None):
        """
        x: (N, ROI, TLEN) float32
        y: (N,) int64
        snr: (N,) float32 (optional)
        """
        self.x = x.astype(np.float32)
        self.y = y.astype(np.int64)
        if snr is None:
            snr = np.array([subject_snr_proxy(self.x[i]) for i in range(len(self.x))], dtype=np.float32)
        self.snr = snr.astype(np.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        # Treat as single-channel "image": (1, ROI, TLEN)
        xi = torch.from_numpy(self.x[i])[None, :, :]
        yi = torch.tensor(self.y[i], dtype=torch.long)
        snri = torch.tensor(self.snr[i], dtype=torch.float32)
        return xi, yi, snri


# -----------------------------
# Embeddings + Blocks
# -----------------------------
def sinusoidal_timestep_embedding(timesteps, dim: int):
    """
    timesteps: (B,) int64
    returns: (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=timesteps.device).float() / half)
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


class ResBlock(nn.Module):
    def __init__(self, ch, emb_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, ch)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class SmallCondUNet(nn.Module):
    """
    Lightweight class-conditional U-Net-ish model for (1, ROI, TLEN).
    """
    def __init__(self, in_ch=1, base=64, time_dim=128, num_classes=4, dropout=0.05):
        super().__init__()
        self.time_dim = time_dim
        self.num_classes = num_classes

        self.class_emb = nn.Embedding(num_classes, time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        self.rb1 = ResBlock(base, time_dim, dropout)
        self.down1 = Down(base)
        self.rb2 = ResBlock(base, time_dim, dropout)

        self.down2 = Down(base)
        self.rb3 = ResBlock(base, time_dim, dropout)

        self.up2 = Up(base)
        self.rb4 = ResBlock(base, time_dim, dropout)

        self.up1 = Up(base)
        self.rb5 = ResBlock(base, time_dim, dropout)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t, y):
        # t: (B,) int64  y: (B,) int64
        temb = sinusoidal_timestep_embedding(t, self.time_dim)
        temb = self.time_mlp(temb)
        cemb = self.class_emb(y)
        emb = temb + cemb

        h0 = self.in_conv(x)
        h1 = self.rb1(h0, emb)
        d1 = self.down1(h1)

        h2 = self.rb2(d1, emb)
        d2 = self.down2(h2)

        h3 = self.rb3(d2, emb)

        u2 = self.up2(h3)
        u2 = u2 + h2  # skip
        h4 = self.rb4(u2, emb)

        u1 = self.up1(h4)
        u1 = u1 + h1  # skip
        h5 = self.rb5(u1, emb)

        out = self.out_conv(F.silu(self.out_norm(h5)))
        return out


# -----------------------------
# EMA
# -----------------------------
class EMA:
    def __init__(self, model: nn.Module, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.backup = None

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k in self.shadow:
            self.shadow[k].mul_(self.decay).add_(msd[k].detach(), alpha=(1.0 - self.decay))

    def apply_to(self, model: nn.Module):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model: nn.Module):
        if self.backup is not None:
            model.load_state_dict(self.backup, strict=True)
            self.backup = None


# -----------------------------
# DDPM schedule helpers
# -----------------------------
def make_beta_schedule(T, beta_start=1e-4, beta_end=2e-2, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device, dtype=torch.float32)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar


def q_sample(x0, t, abar, noise):
    """
    x0: (B,1,ROI,TLEN)
    t: (B,)
    abar: (T,)
    noise: (B,1,ROI,TLEN)
    """
    a = abar[t].view(-1, 1, 1, 1)
    return torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * noise


@torch.no_grad()
def p_sample_loop(model, shape, y, betas, alphas, abar, device, use_ema=None):
    """
    shape: (B,1,ROI,TLEN)
    y: (B,) class labels
    """
    x = torch.randn(shape, device=device)
    T = betas.shape[0]

    for ti in reversed(range(T)):
        t = torch.full((shape[0],), ti, device=device, dtype=torch.long)
        eps = model(x, t, y)

        a_t = alphas[ti]
        abar_t = abar[ti]
        b_t = betas[ti]

        # DDPM mean
        coef1 = 1.0 / torch.sqrt(a_t)
        coef2 = (1.0 - a_t) / torch.sqrt(1.0 - abar_t)
        mean = coef1 * (x - coef2 * eps)

        if ti > 0:
            z = torch.randn_like(x)
            var = b_t
            x = mean + torch.sqrt(var) * z
        else:
            x = mean

    return x


# -----------------------------
# Plot helpers (matplotlib)
# -----------------------------
def save_sample_grid_png(samples: np.ndarray, out_png: str, title: str = ""):
    """
    samples: (N, ROI, TLEN)
    """
    import matplotlib.pyplot as plt

    N, ROI, TLEN = samples.shape
    cols = 2
    rows = int(math.ceil(N / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.5 * rows))
    axes = np.array(axes).reshape(-1)

    vmin = np.percentile(samples, 1)
    vmax = np.percentile(samples, 99)

    im = None
    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")
        if i < N:
            im = ax.imshow(samples[i], aspect="auto", vmin=vmin, vmax=vmax)
            ax.set_title(f"sample {i+1}")
            ax.set_xlabel("time")
            ax.set_ylabel("ROI")

    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def save_train_val_curve_png(history: dict, out_png: str):
    import matplotlib.pyplot as plt

    epochs = history.get("epoch", [])
    tr = history.get("train_loss", [])
    va = history.get("val_loss", [])

    plt.figure(figsize=(7, 4))
    if len(tr) == len(epochs):
        plt.plot(epochs, tr, label="train")
    if len(va) == len(epochs):
        plt.plot(epochs, va, label="val")
    plt.xlabel("epoch")
    plt.ylabel("MSE (eps-space)")
    plt.title("Training/Validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# -----------------------------
# Curriculum helpers
# -----------------------------
def stage_from_epoch(epoch: int, total_epochs: int):
    # 4 stages across epochs
    frac = (epoch + 1) / max(1, total_epochs)
    if frac <= 0.25:
        return 1
    elif frac <= 0.50:
        return 2
    elif frac <= 0.75:
        return 3
    else:
        return 4


def timestep_window_for_stage(stage: int, T: int):
    if stage == 1:
        lo = int(0.75 * T)
        hi = T
    elif stage == 2:
        lo = int(0.50 * T)
        hi = T
    elif stage == 3:
        lo = 0
        hi = T
    else:  # stage 4
        lo = 0
        hi = int(0.50 * T)
        hi = max(1, hi)
    return lo, hi


def subject_fraction_for_stage(stage: int):
    return {1: 0.25, 2: 0.50, 3: 0.75, 4: 1.00}[stage]


def allowed_t_mask_from_ema(ema_loss_t: torch.Tensor, stage: int):
    """
    C2: optional — allow easy->medium->all using quantiles of ema_loss_t.
    If ema_loss_t is not informative (all zeros), allow all.
    """
    if ema_loss_t is None:
        return None
    v = ema_loss_t.detach()
    if torch.all(v <= 0):
        return None

    q33 = torch.quantile(v, 0.33)
    q66 = torch.quantile(v, 0.66)

    if stage == 1:
        return v <= q33
    elif stage == 2:
        return v <= q66
    else:
        return torch.ones_like(v, dtype=torch.bool)


def sample_timesteps(B: int, T: int, stage: int, ema_loss_t: torch.Tensor | None):
    """
    Sample t in stage window (C1), optionally restricted by allowed mask (C2).
    """
    lo, hi = timestep_window_for_stage(stage, T)

    if hi <= lo:
        lo, hi = 0, T

    allowed = allowed_t_mask_from_ema(ema_loss_t, stage)
    if allowed is None:
        # Uniform in window
        t = torch.randint(low=lo, high=hi, size=(B,), device=ema_loss_t.device if ema_loss_t is not None else "cpu")
        return t

    # If allowed mask exists, intersect with window.
    window_mask = torch.zeros_like(allowed, dtype=torch.bool)
    window_mask[lo:hi] = True
    final_mask = allowed & window_mask

    if final_mask.sum() < 2:
        # fallback to window-only
        t = torch.randint(low=lo, high=hi, size=(B,), device=allowed.device)
        return t

    allowed_idx = torch.where(final_mask)[0]
    choice = allowed_idx[torch.randint(0, allowed_idx.numel(), (B,), device=allowed.device)]
    return choice


# -----------------------------
# AMP / GradScaler compatibility
# -----------------------------
def make_amp_tools(device: torch.device, use_amp: bool):
    """
    Returns (autocast_cm_factory, scaler_or_none)
    Works across torch versions:
    - torch.cuda.amp.autocast / GradScaler (older)
    - torch.amp.autocast / GradScaler (newer)
    """
    from contextlib import nullcontext

    if device.type != "cuda":
        return (lambda: nullcontext()), None

    # Autocast
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        autocast_cm = lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp)
        # IMPORTANT: no device_type kwarg here (fixes your error)
        scaler = torch.amp.GradScaler(enabled=use_amp)
        return autocast_cm, scaler

    # Fallback older cuda.amp
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
        autocast_cm = lambda: torch.cuda.amp.autocast(enabled=use_amp)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        return autocast_cm, scaler

    return (lambda: nullcontext()), None


# -----------------------------
# Training core
# -----------------------------
def build_splits_from_npys(args):
    """
    Loads all classes, makes stratified splits, standardizes per-ROI.
    Returns dict with train/val/test datasets and split sizes.
    """
    class_names = ["health", "schz", "adhd", "bd"]
    paths = [args.health, args.schz, args.adhd, args.bd]
    arrays = [load_npy(p) for p in paths]

    # Validate ROI/TLEN consistent
    ROI = arrays[0].shape[1]
    TLEN = arrays[0].shape[2]
    for a in arrays:
        if a.shape[1] != ROI or a.shape[2] != TLEN:
            raise ValueError("All npy files must have same ROI/TLEN.")

    n_per_class = [a.shape[0] for a in arrays]
    splits = stratified_split_indices(n_per_class, seed=args.seed)

    # Gather split arrays
    train_x_list, train_y_list = [], []
    val_x_list, val_y_list = [], []
    test_x_list, test_y_list = [], []

    for c, a in enumerate(arrays):
        tr, va, te = splits[c]
        train_x_list.append(a[tr])
        train_y_list.append(np.full((len(tr),), c, dtype=np.int64))
        val_x_list.append(a[va])
        val_y_list.append(np.full((len(va),), c, dtype=np.int64))
        test_x_list.append(a[te])
        test_y_list.append(np.full((len(te),), c, dtype=np.int64))

    train_x = np.concatenate(train_x_list, axis=0)
    train_y = np.concatenate(train_y_list, axis=0)
    val_x = np.concatenate(val_x_list, axis=0)
    val_y = np.concatenate(val_y_list, axis=0)
    test_x = np.concatenate(test_x_list, axis=0)
    test_y = np.concatenate(test_y_list, axis=0)

    # Standardize using training only
    mu, std = compute_roi_standardizer(train_x)
    train_x = apply_roi_standardizer(train_x, mu, std)
    val_x = apply_roi_standardizer(val_x, mu, std)
    test_x = apply_roi_standardizer(test_x, mu, std)

    # Precompute SNR proxy on standardized signals (stable ranking)
    train_snr = np.array([subject_snr_proxy(train_x[i]) for i in range(train_x.shape[0])], dtype=np.float32)

    train_ds = RoiTimeDataset(train_x, train_y, snr=train_snr)
    val_ds = RoiTimeDataset(val_x, val_y)
    test_ds = RoiTimeDataset(test_x, test_y)

    split_sizes = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    return train_ds, val_ds, test_ds, split_sizes, (ROI, TLEN), (mu, std)


def make_subject_curriculum_indices(train_ds: RoiTimeDataset, stage: int):
    frac = subject_fraction_for_stage(stage)
    N = len(train_ds)
    k = max(1, int(round(frac * N)))
    # easiest = highest SNR
    order = np.argsort(-train_ds.snr)
    return order[:k].tolist()


def evaluate_val(model, val_loader, abar, device, T, num_classes=4):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y, _snr in val_loader:
            x = x.to(device)
            y = y.to(device)

            B = x.size(0)
            t = torch.randint(0, T, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(x)
            xt = q_sample(x, t, abar, noise)
            pred = model(xt, t, y)
            loss = F.mse_loss(pred, noise)
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def train_loop(args, train_ds, val_ds, outdir, base_ckpt=None, do_aug=False):
    ensure_dir(outdir)
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    set_seed(args.seed)

    ROI, TLEN = train_ds.x.shape[1], train_ds.x.shape[2]

    model = SmallCondUNet(
        in_ch=1, base=args.base, time_dim=args.time_dim,
        num_classes=4, dropout=args.dropout
    ).to(device)

    if base_ckpt is not None:
        sd = torch.load(base_ckpt, map_location="cpu")
        model.load_state_dict(sd, strict=True)
        print(f"Loaded base_ckpt weights from: {base_ckpt}")

    ema = EMA(model, decay=0.999) if args.use_ema else None

    betas, alphas, abar = make_beta_schedule(args.T, args.beta_start, args.beta_end, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    autocast_cm, scaler = make_amp_tools(device, args.amp)

    # EMA loss per timestep (C2)
    ema_beta = 0.98
    ema_loss_t = torch.zeros(args.T, device=device, dtype=torch.float32)

    # training history
    history = {"epoch": [], "train_loss": [], "val_loss": [], "best_val": []}
    best_val = float("inf")

    # fixed val loader
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)

    for epoch in range(args.epochs):
        stage = stage_from_epoch(epoch, args.epochs)
        eligible_idx = make_subject_curriculum_indices(train_ds, stage)

        # Create stage-subset loader
        subset = torch.utils.data.Subset(train_ds, eligible_idx)
        train_loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

        model.train()
        ep_losses = []

        for x, y, _snr in train_loader:
            x = x.to(device)
            y = y.to(device)

            B = x.size(0)
            t = sample_timesteps(B=B, T=args.T, stage=stage, ema_loss_t=ema_loss_t)

            noise = torch.randn_like(x)
            xt = q_sample(x, t, abar, noise)

            opt.zero_grad(set_to_none=True)

            with autocast_cm():
                pred = model(xt, t, y)
                # Per-sample loss to update ema_loss_t
                per_ex = ((pred - noise) ** 2).mean(dim=(1, 2, 3))  # (B,)
                loss = per_ex.mean()

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            if ema is not None:
                ema.update(model)

            # Update EMA loss per timestep (vectorized)
            with torch.no_grad():
                sum_loss = torch.zeros(args.T, device=device)
                cnt_loss = torch.zeros(args.T, device=device)
                sum_loss.scatter_add_(0, t, per_ex.detach())
                cnt_loss.scatter_add_(0, t, torch.ones_like(per_ex.detach()))
                mean_loss_t = sum_loss / (cnt_loss + 1e-8)
                mask = cnt_loss > 0
                ema_loss_t[mask] = ema_beta * ema_loss_t[mask] + (1.0 - ema_beta) * mean_loss_t[mask]

            ep_losses.append(loss.item())

        train_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")

        # Validation uses uniform timesteps (no curriculum bias)
        if ema is not None:
            ema.apply_to(model)
        val_loss = evaluate_val(model, val_loader, abar, device, args.T)
        if ema is not None:
            ema.restore(model)

        best_val = min(best_val, val_loss)

        # Save each epoch basic logs + ema_loss_t.npy
        np.save(os.path.join(outdir, "ema_loss_t.npy"), ema_loss_t.detach().cpu().numpy())

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["best_val"].append(best_val)

        print(f"[{epoch+1:03d}/{args.epochs}] stage={stage} train={train_loss:.6f} val={val_loss:.6f} best={best_val:.6f}")

        # Optional sampling each epoch
        if args.sample_every > 0 and ((epoch + 1) % args.sample_every == 0):
            sample_and_save_grid(args, model, ema, betas, alphas, abar, device, outdir, tag=f"epoch_{epoch+1}")

    # Save final artifacts
    torch.save(model.state_dict(), os.path.join(outdir, "clod_fmri.pt"))
    if args.save_ema and ema is not None:
        torch.save(ema.shadow, os.path.join(outdir, "clod_fmri_ema.pt"))

    save_json(os.path.join(outdir, "training_history.json"), history)
    save_train_val_curve_png(history, os.path.join(outdir, "fig_train_val_curves.png"))

    # Final sample grid
    sample_and_save_grid(args, model, ema, betas, alphas, abar, device, outdir, tag="final")

    return history


@torch.no_grad()
def sample_and_save_grid(args, model, ema, betas, alphas, abar, device, outdir, tag="final"):
    """
    Generate a small grid: 2 samples per class => 8 total.
    Saves:
      - final_samples_grid_2perclass.npy (if tag=="final")
      - samples_{tag}.npy (otherwise)
      - fig_samples_{tag}.png
    """
    model.eval()
    if ema is not None:
        ema.apply_to(model)

    ROI = args.roi
    TLEN = args.tlen
    if ROI is None or TLEN is None:
        # infer from model usage; safe fallback
        ROI, TLEN = 116, 152

    n_per_class = 2
    ys = []
    for c in range(4):
        ys += [c] * n_per_class
    y = torch.tensor(ys, device=device, dtype=torch.long)

    x = p_sample_loop(
        model=model,
        shape=(len(ys), 1, ROI, TLEN),
        y=y,
        betas=betas, alphas=alphas, abar=abar,
        device=device
    )
    # Back to numpy (N,ROI,TLEN)
    samples = x[:, 0].detach().cpu().numpy()

    if ema is not None:
        ema.restore(model)

    if tag == "final":
        npy_name = "final_samples_grid_2perclass.npy"
    else:
        npy_name = f"samples_{tag}.npy"

    np.save(os.path.join(outdir, npy_name), samples)
    save_sample_grid_png(samples, os.path.join(outdir, f"fig_samples_{tag}.png"), title=f"{tag} samples (ROI×time)")


def generate_synthetic_per_class(args, base_ckpt, outdir, mu_std=None):
    """
    Sample synthetic subjects per class using BASE checkpoint.
    Returns synthetic array: (N_syn, ROI, TLEN) and labels (N_syn,)
    """
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = SmallCondUNet(in_ch=1, base=args.base, time_dim=args.time_dim, num_classes=4, dropout=args.dropout).to(device)
    sd = torch.load(base_ckpt, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()

    betas, alphas, abar = make_beta_schedule(args.T, args.beta_start, args.beta_end, device=device)

    total = args.aug_per_class * 4
    ys = np.concatenate([np.full((args.aug_per_class,), c, dtype=np.int64) for c in range(4)], axis=0)
    y = torch.tensor(ys, device=device, dtype=torch.long)

    x = p_sample_loop(
        model=model,
        shape=(total, 1, args.roi, args.tlen),
        y=y,
        betas=betas, alphas=alphas, abar=abar,
        device=device
    )
    syn = x[:, 0].detach().cpu().numpy().astype(np.float32)

    # Save raw synthetic pack
    np.save(os.path.join(outdir, f"synthetic_all_{total}.npy"), syn)
    np.save(os.path.join(outdir, f"synthetic_labels_{total}.npy"), ys)

    return syn, ys


# -----------------------------
# Main modes
# -----------------------------
def train_base(args):
    train_ds, val_ds, test_ds, split_sizes, (ROI, TLEN), (mu, std) = build_splits_from_npys(args)
    args.roi, args.tlen = ROI, TLEN

    # Save config
    ensure_dir(args.outdir)
    cfg = {
        "mode": "train",
        "seed": args.seed,
        "device": args.device,
        "split_sizes": split_sizes,
        "T": args.T,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "amp": bool(args.amp),
        "use_ema": bool(args.use_ema),
        "base": args.base,
        "time_dim": args.time_dim,
        "dropout": args.dropout,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
    }
    save_json(os.path.join(args.outdir, "run_config.json"), cfg)

    # Train
    history = train_loop(args, train_ds, val_ds, args.outdir, base_ckpt=None, do_aug=False)
    return history


def train_aug(args):
    if args.base_ckpt is None or not os.path.isfile(args.base_ckpt):
        raise FileNotFoundError(f"--base_ckpt not found: {args.base_ckpt}")

    train_ds, val_ds, test_ds, split_sizes, (ROI, TLEN), (mu, std) = build_splits_from_npys(args)
    args.roi, args.tlen = ROI, TLEN

    # Generate synthetic from base
    print(f"Generating synthetic data from: {args.base_ckpt}")
    syn_x, syn_y = generate_synthetic_per_class(args, args.base_ckpt, args.outdir)

    # Build augmented train set = real train + synthetic
    real_x = train_ds.x  # standardized
    real_y = train_ds.y
    aug_x = np.concatenate([real_x, syn_x], axis=0)
    aug_y = np.concatenate([real_y, syn_y], axis=0)

    # Build augmented dataset (SNR computed for curriculum)
    aug_train_ds = RoiTimeDataset(aug_x, aug_y)

    aug_split_sizes = {
        "train_real": int(real_x.shape[0]),
        "train_aug": int(aug_x.shape[0]),
        "val": len(val_ds),
        "test": len(test_ds),
    }

    cfg = {
        "mode": "train_aug",
        "seed": args.seed,
        "device": args.device,
        "split_sizes": aug_split_sizes,
        "aug_per_class": args.aug_per_class,
        "base_ckpt": args.base_ckpt,
        "aug_finetune": bool(args.aug_finetune),
        "T": args.T,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "amp": bool(args.amp),
        "use_ema": bool(args.use_ema),
        "base": args.base,
        "time_dim": args.time_dim,
        "dropout": args.dropout,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
    }
    ensure_dir(args.outdir)
    save_json(os.path.join(args.outdir, "run_config.json"), cfg)

    # Fine-tune from base_ckpt if requested
    base_ckpt = args.base_ckpt if args.aug_finetune else None
    history = train_loop(args, aug_train_ds, val_ds, args.outdir, base_ckpt=base_ckpt, do_aug=True)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="train", choices=["train", "train_aug"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    # data
    p.add_argument("--health", type=str, required=True)
    p.add_argument("--schz", type=str, required=True)
    p.add_argument("--adhd", type=str, required=True)
    p.add_argument("--bd", type=str, required=True)

    # diffusion/training
    p.add_argument("--T", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--beta_start", type=float, default=1e-4)
    p.add_argument("--beta_end", type=float, default=2e-2)

    # model
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.05)

    # amp/ema
    p.add_argument("--amp", action="store_true")
    p.add_argument("--use_ema", action="store_true")
    p.add_argument("--save_ema", action="store_true")

    # sampling frequency during training
    p.add_argument("--sample_every", type=int, default=0, help="If >0, saves sample grid every N epochs")

    # aug options
    p.add_argument("--base_ckpt", type=str, default=None)
    p.add_argument("--aug_per_class", type=int, default=80)
    p.add_argument("--aug_finetune", action="store_true")

    # output
    p.add_argument("--outdir", type=str, default="out_base")

    args = p.parse_args()

    # will be set after data load
    args.roi = None
    args.tlen = None

    if args.mode == "train":
        train_base(args)
    else:
        train_aug(args)


if __name__ == "__main__":
    main()
