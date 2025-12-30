import os
import json
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Small helpers
# -------------------------
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def savefig(path, dpi=200):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()

def try_load_json(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def find_first(patterns):
    for p in patterns:
        hits = glob.glob(p)
        if hits:
            return hits[0]
    return None

def load_npy_if_exists(path):
    if path and os.path.exists(path):
        return np.load(path, allow_pickle=False)
    return None

def flatten_stats(arr):
    """Return mean,std,min,max,p01,p99 for numeric array."""
    x = arr.astype(np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(mean=np.nan, std=np.nan, min=np.nan, max=np.nan, p01=np.nan, p99=np.nan)
    return dict(
        mean=float(np.mean(x)),
        std=float(np.std(x)),
        min=float(np.min(x)),
        max=float(np.max(x)),
        p01=float(np.quantile(x, 0.01)),
        p99=float(np.quantile(x, 0.99)),
    )

def roi_mean_std(arr):
    """
    arr: (N, ROI, T)
    Returns:
      mu_roi: (ROI,), std_roi: (ROI,)
    """
    # per sample mean/std per ROI across time, then average over samples
    mu = np.mean(arr, axis=2)       # (N, ROI)
    sd = np.std(arr, axis=2)        # (N, ROI)
    return np.mean(mu, axis=0), np.mean(sd, axis=0)

def avg_psd(arr):
    """
    arr: (N, ROI, T)
    PSD over time dimension (T) using rFFT.
    Returns: freqs_idx (K,), psd_avg (K,)
    """
    x = arr.astype(np.float64)
    x = x - np.mean(x, axis=2, keepdims=True)
    fft = np.fft.rfft(x, axis=2)              # (N, ROI, K)
    psd = (np.abs(fft) ** 2)                  # power
    psd_avg = np.mean(psd, axis=(0, 1))       # (K,)
    freqs = np.arange(psd_avg.shape[0])       # index freq (no TR available)
    return freqs, psd_avg

def avg_autocorr(arr, max_lag=40):
    """
    arr: (N, ROI, T)
    Return mean autocorrelation curve over ROIs+samples up to max_lag.
    """
    x = arr.astype(np.float64)
    x = x - np.mean(x, axis=2, keepdims=True)
    denom = np.sum(x * x, axis=2, keepdims=True) + 1e-12
    acs = []
    for lag in range(max_lag + 1):
        num = np.sum(x[:, :, : x.shape[2] - lag] * x[:, :, lag:], axis=2, keepdims=True)
        ac = (num / denom).squeeze(-1)  # (N, ROI)
        acs.append(np.mean(ac))
    lags = np.arange(max_lag + 1)
    return lags, np.array(acs)

# -------------------------
# 1) Pipeline diagram
# -------------------------
def make_pipeline_fig(save_path):
    plt.figure(figsize=(10, 3.2))
    ax = plt.gca()
    ax.axis("off")

    def box(x, y, w, h, text):
        rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=2))

    # Boxes
    box(0.02, 0.35, 0.18, 0.35, "Real ROI×Time\n(.npy per class)")
    box(0.25, 0.35, 0.20, 0.35, "BASE Training\n(DDPM + CLoD)")
    box(0.50, 0.35, 0.20, 0.35, "Sample Synthetic\n(per class)")
    box(0.75, 0.35, 0.22, 0.35, "AUG Fine-tune\n(Real + Synth)")

    # Arrows
    arrow(0.20, 0.525, 0.25, 0.525)
    arrow(0.45, 0.525, 0.50, 0.525)
    arrow(0.70, 0.525, 0.75, 0.525)

    # Outputs
    ax.text(0.50, 0.08, "Outputs: sample heatmaps • train/val curves • summary statistics",
            ha="center", va="center", fontsize=10)

    savefig(save_path)

# -------------------------
# 2) Curriculum figure (C1, C3, optional C2)
# -------------------------
def make_curriculum_fig(save_path, run_meta_path=None, ema_loss_t_path=None, T_default=200):
    meta = try_load_json(run_meta_path)
    if meta and "T" in meta:
        T = int(meta["T"])
        cur = meta.get("curriculum", {})
        t_windows = cur.get("t_windows", [(0.75, 1.0), (0.50, 1.0), (0.0, 1.0), (0.0, 0.5)])
        subject_fracs = cur.get("subject_fracs", [0.25, 0.50, 0.75, 1.0])
    else:
        T = T_default
        t_windows = [(0.75, 1.0), (0.50, 1.0), (0.0, 1.0), (0.0, 0.5)]
        subject_fracs = [0.25, 0.50, 0.75, 1.0]

    ema_loss = load_npy_if_exists(ema_loss_t_path)  # optional: (T,)

    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.1, 0.9])

    # (a) C1: timestep windows
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title("C1: Timestep (Noise) Curriculum Windows")
    ax1.set_xlabel("timestep t")
    ax1.set_ylabel("stage")
    ax1.set_yticks([1, 2, 3, 4])
    ax1.set_ylim(0.5, 4.5)
    ax1.set_xlim(0, T)

    for s, (a, b) in enumerate(t_windows, start=1):
        tmin = int(np.floor(a * T))
        tmax = int(np.ceil(b * T))
        ax1.plot([tmin, tmax], [s, s], linewidth=10, solid_capstyle="butt")
        ax1.text((tmin + tmax) / 2, s + 0.15, f"[{a:.2f}T, {b:.2f}T)", ha="center", fontsize=9)

    # (b) C2: EMA loss per t (if available)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_title("C2: Denoising Difficulty (EMA loss per timestep) — optional")
    ax2.set_xlabel("timestep t")
    ax2.set_ylabel("EMA loss")
    if ema_loss is not None and ema_loss.ndim == 1 and ema_loss.shape[0] == T:
        ax2.plot(np.arange(T), ema_loss)
        q1, q2 = np.quantile(ema_loss, [0.33, 0.66])
        ax2.axhline(q1, linestyle="--")
        ax2.axhline(q2, linestyle="--")
        ax2.text(5, q1, " q33", va="bottom", fontsize=9)
        ax2.text(5, q2, " q66", va="bottom", fontsize=9)
    else:
        ax2.text(0.5, 0.5,
                 "No ema_loss_t.npy found.\nIf you want this panel, save ema_loss_t during training.",
                 ha="center", va="center", transform=ax2.transAxes)

    # (c) C3: subject fraction schedule
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.set_title("C3: Subject Curriculum (fraction of easiest subjects used per stage)")
    ax3.set_xlabel("stage")
    ax3.set_ylabel("fraction of train subjects")
    ax3.set_xticks([1, 2, 3, 4])
    ax3.set_ylim(0, 1.05)
    ax3.plot([1, 2, 3, 4], subject_fracs, marker="o")
    for i, v in enumerate(subject_fracs, start=1):
        ax3.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)

    savefig(save_path)

# -------------------------
# 3) Sample heatmaps (BASE vs AUG)
# -------------------------
def make_samples_grid(save_path, samples_npy_path, title):
    arr = load_npy_if_exists(samples_npy_path)
    if arr is None:
        print(f"[skip] samples not found: {samples_npy_path}")
        return
    if arr.ndim == 2:
        arr = arr[None, ...]  # (1,ROI,T)
    if arr.ndim != 3:
        print(f"[skip] unexpected samples shape: {arr.shape}")
        return

    N, ROI, T = arr.shape
    # Expect 8 samples (2 per class), but handle general N
    # We'll draw up to 8 in a 4x2 grid if possible.
    n_show = min(N, 8)
    nrows, ncols = (4, 2) if n_show >= 8 else (int(np.ceil(n_show / 2)), 2)

    # Consistent scaling (robust): use 1%/99% over shown samples
    vmin = np.quantile(arr[:n_show], 0.01)
    vmax = np.quantile(arr[:n_show], 0.99)

    plt.figure(figsize=(10, 10))
    plt.suptitle(title)

    for i in range(n_show):
        ax = plt.subplot(nrows, ncols, i + 1)
        im = ax.imshow(arr[i], aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(f"sample {i+1}")
        ax.set_xlabel("time")
        ax.set_ylabel("ROI")

    plt.colorbar(im, fraction=0.02, pad=0.02)
    savefig(save_path)

# -------------------------
# 4) Train/Val curves
# -------------------------
def load_training_history(outdir):
    # expected: training_history.json OR history.json OR log.json
    cand = [
        os.path.join(outdir, "training_history.json"),
        os.path.join(outdir, "history.json"),
        os.path.join(outdir, "log_history.json"),
    ]
    for p in cand:
        if os.path.exists(p):
            try:
                data = try_load_json(p)
                # Accept list[dict]
                if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                    return data, p
            except Exception:
                pass
    return None, None

def make_train_val_curves(save_path, base_dir, aug_dir):
    base_hist, base_path = load_training_history(base_dir)
    aug_hist, aug_path = load_training_history(aug_dir)

    if base_hist is None and aug_hist is None:
        print("[skip] No training_history.json found in base/aug dirs.")
        return

    plt.figure(figsize=(9, 4.5))
    plt.title("Train/Val Curves (BASE vs AUG)")
    plt.xlabel("epoch")
    plt.ylabel("loss")

    def plot_hist(hist, label_prefix):
        epochs = []
        train_loss = []
        val_loss = []
        for r in hist:
            ep = r.get("epoch", None)
            tr = r.get("train_loss", None)
            va = r.get("val_loss", None)
            if ep is None:
                ep = len(epochs) + 1
            epochs.append(ep)
            train_loss.append(tr if tr is not None else np.nan)
            val_loss.append(va if va is not None else np.nan)
        plt.plot(epochs, train_loss, label=f"{label_prefix} train")
        plt.plot(epochs, val_loss, label=f"{label_prefix} val")

    if base_hist is not None:
        plot_hist(base_hist, "BASE")
        print(f"[ok] BASE history: {base_path}")
    if aug_hist is not None:
        plot_hist(aug_hist, "AUG")
        print(f"[ok] AUG history:  {aug_path}")

    plt.legend()
    savefig(save_path)

# -------------------------
# 5) Distribution comparisons
# -------------------------
def make_distribution_compare(save_path, real_paths, base_samples_path=None, aug_samples_path=None):
    # Load real arrays
    real_arrays = []
    real_labels = []
    for name, p in real_paths.items():
        arr = load_npy_if_exists(p)
        if arr is None:
            print(f"[warn] missing real file: {p}")
            continue
        real_arrays.append(arr)
        real_labels.append(name)
    if not real_arrays:
        print("[skip] no real arrays loaded.")
        return
    real_all = np.concatenate(real_arrays, axis=0)  # (N,ROI,T)

    base_samp = load_npy_if_exists(base_samples_path)
    aug_samp = load_npy_if_exists(aug_samples_path)

    # Stats for scaling
    vmin = np.quantile(real_all, 0.01)
    vmax = np.quantile(real_all, 0.99)

    plt.figure(figsize=(10, 7))

    # (a) Histogram
    ax1 = plt.subplot(2, 1, 1)
    ax1.set_title("Value distributions (clipped to real p01/p99)")
    ax1.set_xlabel("value")
    ax1.set_ylabel("density")

    def clip_flat(a):
        x = a.ravel()
        x = x[np.isfinite(x)]
        x = x[(x >= vmin) & (x <= vmax)]
        return x

    ax1.hist(clip_flat(real_all), bins=80, density=True, histtype="step", linewidth=2, label="REAL")
    if base_samp is not None:
        ax1.hist(clip_flat(base_samp), bins=80, density=True, histtype="step", linewidth=2, label="GEN BASE")
    if aug_samp is not None:
        ax1.hist(clip_flat(aug_samp), bins=80, density=True, histtype="step", linewidth=2, label="GEN AUG")
    ax1.legend()

    # (b) ROI mean/std scatter
    ax2 = plt.subplot(2, 2, 3)
    ax3 = plt.subplot(2, 2, 4)

    real_mu, real_sd = roi_mean_std(real_all)

    ax2.set_title("ROI mean: real vs generated")
    ax2.set_xlabel("real ROI mean")
    ax2.set_ylabel("generated ROI mean")
    ax2.plot([real_mu.min(), real_mu.max()], [real_mu.min(), real_mu.max()], linestyle="--")

    ax3.set_title("ROI std: real vs generated")
    ax3.set_xlabel("real ROI std")
    ax3.set_ylabel("generated ROI std")
    ax3.plot([real_sd.min(), real_sd.max()], [real_sd.min(), real_sd.max()], linestyle="--")

    if base_samp is not None:
        bmu, bsd = roi_mean_std(base_samp)
        ax2.scatter(real_mu, bmu, s=10, alpha=0.7, label="BASE")
        ax3.scatter(real_sd, bsd, s=10, alpha=0.7, label="BASE")

    if aug_samp is not None:
        amu, asd = roi_mean_std(aug_samp)
        ax2.scatter(real_mu, amu, s=10, alpha=0.7, label="AUG")
        ax3.scatter(real_sd, asd, s=10, alpha=0.7, label="AUG")

    ax2.legend()
    ax3.legend()

    savefig(save_path)

# -------------------------
# 6) Temporal structure: PSD + autocorr
# -------------------------
def make_temporal_structure(save_path, real_all, base_samp=None, aug_samp=None):
    plt.figure(figsize=(10, 6))

    # PSD
    ax1 = plt.subplot(2, 1, 1)
    ax1.set_title("Average PSD over time (rFFT index frequency)")
    ax1.set_xlabel("frequency index")
    ax1.set_ylabel("power")

    fr, psd_r = avg_psd(real_all)
    ax1.plot(fr, psd_r, label="REAL")

    if base_samp is not None:
        fb, psd_b = avg_psd(base_samp)
        ax1.plot(fb, psd_b, label="GEN BASE")
    if aug_samp is not None:
        fa, psd_a = avg_psd(aug_samp)
        ax1.plot(fa, psd_a, label="GEN AUG")
    ax1.legend()

    # Autocorrelation
    ax2 = plt.subplot(2, 1, 2)
    ax2.set_title("Average autocorrelation over time")
    ax2.set_xlabel("lag")
    ax2.set_ylabel("autocorr")

    l, ac_r = avg_autocorr(real_all, max_lag=40)
    ax2.plot(l, ac_r, label="REAL")

    if base_samp is not None:
        lb, ac_b = avg_autocorr(base_samp, max_lag=40)
        ax2.plot(lb, ac_b, label="GEN BASE")
    if aug_samp is not None:
        la, ac_a = avg_autocorr(aug_samp, max_lag=40)
        ax2.plot(la, ac_a, label="GEN AUG")
    ax2.legend()

    savefig(save_path)

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--health", required=True)
    ap.add_argument("--schz", required=True)
    ap.add_argument("--adhd", required=True)
    ap.add_argument("--bd", required=True)

    ap.add_argument("--base_dir", default="out_base")
    ap.add_argument("--aug_dir", default="out_aug")
    ap.add_argument("--save_dir", default="paper_figs")

    # Optional: if you saved EMA timestep losses during training
    ap.add_argument("--ema_loss_base", default=None)

    # Prefer these sample file names if they exist
    ap.add_argument("--base_samples", default=None)
    ap.add_argument("--aug_samples", default=None)

    args = ap.parse_args()
    ensure_dir(args.save_dir)

    # Locate default sample files if not provided
    base_samples = args.base_samples or find_first([
        os.path.join(args.base_dir, "final_samples_grid_2perclass.npy"),
        os.path.join(args.base_dir, "samples_*.npy"),
    ])
    aug_samples = args.aug_samples or find_first([
        os.path.join(args.aug_dir, "final_samples_grid_2perclass.npy"),
        os.path.join(args.aug_dir, "samples_*.npy"),
    ])

    # 1) Pipeline
    make_pipeline_fig(os.path.join(args.save_dir, "fig_pipeline.png"))
    print("[ok] fig_pipeline.png")

    # 2) Curriculum (reads run_meta.json if present)
    run_meta_base = os.path.join(args.base_dir, "run_meta.json")
    make_curriculum_fig(
        os.path.join(args.save_dir, "fig_curriculum.png"),
        run_meta_path=run_meta_base,
        ema_loss_t_path=args.ema_loss_base
    )
    print("[ok] fig_curriculum.png")

    # 3) Sample grids
    if base_samples:
        make_samples_grid(os.path.join(args.save_dir, "fig_samples_base.png"), base_samples, "BASE samples (ROI×time)")
        print("[ok] fig_samples_base.png")
    else:
        print("[skip] no BASE samples .npy found")

    if aug_samples:
        make_samples_grid(os.path.join(args.save_dir, "fig_samples_aug.png"), aug_samples, "AUG samples (ROI×time)")
        print("[ok] fig_samples_aug.png")
    else:
        print("[skip] no AUG samples .npy found")

    # 4) Train/Val curves (requires training_history.json in dirs)
    make_train_val_curves(os.path.join(args.save_dir, "fig_train_val_curves.png"), args.base_dir, args.aug_dir)
    print("[done] train/val curves (if history exists)")

    # Load real data for distribution + temporal plots
    real_paths = {"health": args.health, "schz": args.schz, "adhd": args.adhd, "bd": args.bd}
    real_arrays = []
    for k, p in real_paths.items():
        arr = load_npy_if_exists(p)
        if arr is None:
            raise FileNotFoundError(f"Missing real file: {p}")
        real_arrays.append(arr)
    real_all = np.concatenate(real_arrays, axis=0)

    base_samp = load_npy_if_exists(base_samples) if base_samples else None
    aug_samp = load_npy_if_exists(aug_samples) if aug_samples else None

    # 5) Distribution compare
    make_distribution_compare(
        os.path.join(args.save_dir, "fig_distribution_compare.png"),
        real_paths=real_paths,
        base_samples_path=base_samples,
        aug_samples_path=aug_samples
    )
    print("[ok] fig_distribution_compare.png")

    # 6) Temporal structure
    make_temporal_structure(
        os.path.join(args.save_dir, "fig_temporal_structure.png"),
        real_all=real_all,
        base_samp=base_samp,
        aug_samp=aug_samp
    )
    print("[ok] fig_temporal_structure.png")

    print(f"\nAll figures saved in: {args.save_dir}")

if __name__ == "__main__":
    main()

'''ino bezanam baraye ejraye in
python make_figures.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy `
  --base_dir out_base --aug_dir out_aug --save_dir paper_figs
Optional:'''