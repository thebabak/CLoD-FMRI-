import os, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- same split as training ----------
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
    rng.shuffle(train_idx); rng.shuffle(val_idx); rng.shuffle(test_idx)
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)

# ---------- data ----------
def load_group(path: str, label: int):
    X = np.load(path).astype(np.float32)
    if X.ndim != 3 or X.shape[1:] != (116, 152):
        raise ValueError(f"{path} must be (N,116,152). Got {X.shape}")
    y = np.full((X.shape[0],), label, dtype=np.int64)
    return X, y

def load_all(health, schz, adhd, bd):
    Xh, yh = load_group(health, 0)
    Xs, ys = load_group(schz, 1)
    Xa, ya = load_group(adhd, 2)
    Xb, yb = load_group(bd, 3)
    X = np.concatenate([Xh, Xs, Xa, Xb], axis=0)
    y = np.concatenate([yh, ys, ya, yb], axis=0)
    return X, y

def per_roi_zscore_fit(X_train: np.ndarray):
    mean = X_train.mean(axis=(0,2), keepdims=True).astype(np.float32)  # (1,116,1)
    std  = (X_train.std(axis=(0,2), keepdims=True) + 1e-6).astype(np.float32)
    return mean, std

def per_roi_zscore_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return ((X - mean) / std).astype(np.float32)

# ---------- model (must match training) ----------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        import math
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / (half - 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0,1))
        return emb

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)

class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 4, stride=2, padding=1)
    def forward(self, x): return self.op(x)

class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)
    def forward(self, x): return self.op(x)

class CondUNet2D(nn.Module):
    def __init__(self, in_ch=1, base=64, time_dim=128, n_classes=4, dropout=0.0):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )
        self.class_emb = nn.Embedding(n_classes, time_dim)

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.rb1 = ResidualBlock(base, base, time_dim, dropout); self.down1 = Down(base)
        self.rb2 = ResidualBlock(base, base*2, time_dim, dropout); self.down2 = Down(base*2)

        self.mid1 = ResidualBlock(base*2, base*2, time_dim, dropout)
        self.mid2 = ResidualBlock(base*2, base*2, time_dim, dropout)

        self.up2 = Up(base*2)
        self.rb3 = ResidualBlock(base*2 + base*2, base, time_dim, dropout)

        self.up1 = Up(base)
        self.rb4 = ResidualBlock(base + base, base, time_dim, dropout)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t, y):
        t_emb = self.time_mlp(t) + self.class_emb(y)
        h0 = self.in_conv(x)
        h1 = self.rb1(h0, t_emb); d1 = self.down1(h1)
        h2 = self.rb2(d1, t_emb); d2 = self.down2(h2)
        m  = self.mid2(self.mid1(d2, t_emb), t_emb)
        u2 = self.up2(m); u2 = torch.cat([u2, h2], dim=1); u2 = self.rb3(u2, t_emb)
        u1 = self.up1(u2); u1 = torch.cat([u1, h1], dim=1); u1 = self.rb4(u1, t_emb)
        return self.out_conv(F.silu(self.out_norm(u1)))

# ---------- diffusion schedule for q_sample ----------
class DiffusionSchedule:
    def __init__(self, T=200, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = int(T)
        betas = torch.linspace(beta_start, beta_end, self.T, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        self.device = device

    def q_sample(self, x0, t, noise):
        a = self.sqrt_alpha_bar[t].view(-1,1,1,1)
        b = self.sqrt_one_minus_alpha_bar[t].view(-1,1,1,1)
        return a*x0 + b*noise

@torch.no_grad()
def eval_test_mse(ckpt_path, device, health, schz, adhd, bd):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    seed = int(args.get("seed", 0))

    # load real data, split same way
    X, y = load_all(health, schz, adhd, bd)
    tr_idx, va_idx, te_idx = stratified_split_indices(y, seed=seed)
    X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
    y_te = y[te_idx]

    # z-score: use checkpoint mean/std if present (preferred), else compute from real train
    if "mean" in ckpt and "std" in ckpt:
        mean, std = ckpt["mean"], ckpt["std"]
    else:
        mean, std = per_roi_zscore_fit(X_tr_raw)

    X_te = per_roi_zscore_apply(X_te_raw, mean, std)

    # rebuild model & diffusion from saved args
    base = int(args.get("base", 64))
    time_dim = int(args.get("time_dim", 128))
    dropout = float(args.get("dropout", 0.0))
    T = int(args.get("T", 200))
    beta_start = float(args.get("beta_start", 1e-4))
    beta_end = float(args.get("beta_end", 0.02))

    model = CondUNet2D(1, base, time_dim, 4, dropout).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    diff = DiffusionSchedule(T=T, beta_start=beta_start, beta_end=beta_end, device=device)

    # evaluate uniform t
    bs = 64
    losses = []
    for i in range(0, len(y_te), bs):
        xb = torch.from_numpy(X_te[i:i+bs]).to(device).unsqueeze(1)
        yb = torch.from_numpy(y_te[i:i+bs]).long().to(device)
        B = xb.shape[0]
        t = torch.randint(0, diff.T, (B,), device=device)
        eps = torch.randn_like(xb)
        xt = diff.q_sample(xb, t, eps)
        eps_hat = model(xt, t, yb)
        losses.append(F.mse_loss(eps_hat, eps, reduction="mean").item())
    return float(np.mean(losses))

def read_history(run_dir):
    p = os.path.join(run_dir, "training_history.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def best_epoch_from_history(hist):
    if hist is None: return None
    v = np.array(hist.get("val_mse", []), dtype=np.float64)
    if v.size == 0: return None
    return int(np.argmin(v) + 1), float(np.min(v)), float(v[-1]), float(hist["train_mse"][-1])

def try_sample_diversity(run_dir):
    # if you used --make_image_after_train this file exists
    # final_samples_grid_{n}perclass.npy
    for fn in os.listdir(run_dir):
        if fn.startswith("final_samples_grid_") and fn.endswith(".npy"):
            arr = np.load(os.path.join(run_dir, fn)).astype(np.float32)  # (N,116,152)
            # simple diversity proxy: average std across samples, then mean over pixels
            std_map = arr.std(axis=0)
            return float(std_map.mean()), fn
    return None, None

def make_table(rows):
    # pretty print as markdown (no pandas needed)
    headers = list(rows[0].keys())
    colw = {h: max(len(h), *(len(str(r[h])) for r in rows)) for h in headers}
    def fmt_row(r):
        return "| " + " | ".join(str(r[h]).ljust(colw[h]) for h in headers) + " |"
    sep = "| " + " | ".join("-"*colw[h] for h in headers) + " |"
    out = [fmt_row({h:h for h in headers}), sep]
    out += [fmt_row(r) for r in rows]
    return "\n".join(out)

def save_csv(rows, out_path):
    headers = list(rows[0].keys())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in headers) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default="out_base")
    ap.add_argument("--aug_dir", default="out_aug")
    ap.add_argument("--health", required=True)
    ap.add_argument("--schz", required=True)
    ap.add_argument("--adhd", required=True)
    ap.add_argument("--bd", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    def summarize(run_dir, label):
        ckpt = os.path.join(run_dir, "clod_fmri.pt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = c.get("args", {})
        mode = a.get("mode", "unknown")
        epochs = a.get("epochs", "unknown")
        bs = a.get("batch_size", "unknown")
        aug_per_class = a.get("aug_per_class", 0)
        best_val = c.get("best_val", "unknown")

        hist = read_history(run_dir)
        be, bval_hist, last_val, last_train = (None, None, None, None)
        if hist is not None:
            tmp = best_epoch_from_history(hist)
            if tmp is not None:
                be, bval_hist, last_val, last_train = tmp

        test_mse = eval_test_mse(ckpt, device, args.health, args.schz, args.adhd, args.bd)

        div, div_file = try_sample_diversity(run_dir)

        return {
            "Run": label,
            "Folder": run_dir,
            "Mode": mode,
            "Epochs": epochs,
            "Batch": bs,
            "AugPerClass": aug_per_class,
            "BestVal(ckpt)": (f"{best_val:.6f}" if isinstance(best_val, float) else str(best_val)),
            "BestEpoch(hist)": (be if be is not None else "NA"),
            "BestVal(hist)": (f"{bval_hist:.6f}" if bval_hist is not None else "NA"),
            "LastVal(hist)": (f"{last_val:.6f}" if last_val is not None else "NA"),
            "TestMSE(real)": f"{test_mse:.6f}",
            "SampleDiversity(mean std)": (f"{div:.6f}" if div is not None else "NA"),
            "DiversityFile": (div_file if div_file is not None else "NA"),
        }

    rows = [
        summarize(args.base_dir, "Original (Real-only)"),
        summarize(args.aug_dir, "Augmented (Real + Synthetic)"),
    ]

    print("\nAUTO-COMPUTED COMPARISON TABLE:\n")
    print(make_table(rows))

    out_csv = "comparison_table.csv"
    save_csv(rows, out_csv)
    print(f"\nSaved CSV: {out_csv}")

if __name__ == "__main__":
    main()
#python compare_runs.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --device cuda
'''
#inkararo bokon
  1- python compare_runs.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --device cuda
  2-  python augmentationtraining.py --mode train_aug --device cuda --amp --use_ema --save_ema `
  --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy `
  --base_ckpt "out_base\clod_fmri.pt" --aug_per_class 80 --aug_finetune `
  --epochs 40 --batch_size 32 --outdir out_aug --make_image_after_train
  3- python compare_runs.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --device cuda

'''