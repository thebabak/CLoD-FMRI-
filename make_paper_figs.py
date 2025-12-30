import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow

# ----------------------------
# Helpers
# ----------------------------
def load_first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return np.load(p)
    return None

def flatten_clip(x, lo, hi):
    x = x.reshape(-1)
    x = np.clip(x, lo, hi)
    return x

def roi_stats(x):  # x: (N, R, T)
    # ROI mean/std across (subjects,time)
    mu = x.mean(axis=(0,2))           # (R,)
    sd = x.std(axis=(0,2))            # (R,)
    return mu, sd

def avg_psd(x):  # x: (N,R,T)
    # rFFT over time, average power across subjects and ROIs
    X = np.fft.rfft(x, axis=-1)
    P = (np.abs(X) ** 2)
    return P.mean(axis=(0,1))  # (F,)

def avg_autocorr(x, max_lag=40):  # x: (N,R,T)
    # average autocorrelation (normalized) over subjects & ROIs
    N,R,T = x.shape
    x0 = x - x.mean(axis=-1, keepdims=True)
    denom = (x0**2).sum(axis=-1, keepdims=True) + 1e-8
    ac = []
    for lag in range(max_lag+1):
        num = (x0[..., :T-lag] * x0[..., lag:]).sum(axis=-1, keepdims=False)
        ac.append((num / denom.squeeze(-1)).mean())
    return np.array(ac)

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

# ----------------------------
# Figure 1: Pipeline diagram
# ----------------------------
def fig_pipeline(out="fig_pipeline.png"):
    plt.figure(figsize=(12,3), dpi=200)
    ax = plt.gca()
    ax.axis("off")

    boxes = [
        ("Real ROI×Time\n(.npy per class)", 0.05, 0.30, 0.20, 0.40),
        ("BASE Training\n(DDPM + CLoD)",     0.30, 0.30, 0.20, 0.40),
        ("Sample Synthetic\n(per class)",    0.55, 0.30, 0.18, 0.40),
        ("AUG Fine-tune\n(Real + Synth)",    0.77, 0.30, 0.20, 0.40),
    ]
    for txt, x,y,w,h in boxes:
        ax.add_patch(Rectangle((x,y), w,h, fill=False, linewidth=2))
        ax.text(x+w/2, y+h/2, txt, ha="center", va="center", fontsize=12)

    arrows = [(0.25,0.50,0.05,0), (0.50,0.50,0.05,0), (0.73,0.50,0.04,0)]
    for x,y,dx,dy in arrows:
        ax.add_patch(FancyArrow(x,y,dx,dy, width=0.01, head_width=0.04, head_length=0.02))

    ax.text(0.5, 0.08, "Outputs: sample heatmaps • train/val curves • summary statistics",
            ha="center", va="center", fontsize=12)
    savefig(out)

# ----------------------------
# Figure 2: Curriculum plot
# ----------------------------
def fig_curriculum(T=200, out="fig_curriculum.png", ema_loss_t_path=None):
    fig, axes = plt.subplots(3,1, figsize=(10,7), dpi=200)

    # C1 windows
    ax = axes[0]
    ax.set_title("C1: Timestep (Noise) Curriculum Windows")
    ax.set_xlabel("timestep t")
    ax.set_ylabel("stage")
    stages = [
        (1, int(0.75*T), T, "[0.75T, 1.00T)"),
        (2, int(0.50*T), T, "[0.50T, 1.00T)"),
        (3, 0,           T, "[0.00T, 1.00T)"),
        (4, 0,       int(0.50*T), "[0.00T, 0.50T)"),
    ]
    for s, a, b, lab in stages:
        ax.barh(s, b-a, left=a)
        ax.text((a+b)/2, s+0.15, lab, ha="center", va="bottom", fontsize=9)
    ax.set_xlim(0,T)
    ax.set_yticks([1,2,3,4])

    # C2 EMA loss per t (optional)
    ax = axes[1]
    ax.set_title("C2: Denoising Difficulty (EMA loss per timestep) — optional")
    ax.set_xlabel("timestep t")
    ax.set_ylabel("EMA loss")
    if ema_loss_t_path and os.path.exists(ema_loss_t_path):
        ema = np.load(ema_loss_t_path)
        ax.plot(np.arange(len(ema)), ema)
    else:
        ax.text(0.5, 0.5,
                "No ema_loss_t.npy found.\nIf you want this panel, save ema_loss_t during training.",
                ha="center", va="center", transform=ax.transAxes)

    # C3 subject fraction schedule
    ax = axes[2]
    ax.set_title("C3: Subject Curriculum (fraction of easiest subjects used per stage)")
    ax.set_xlabel("stage")
    ax.set_ylabel("fraction of train subjects")
    xs = np.array([1,2,3,4])
    ys = np.array([0.25,0.50,0.75,1.00])
    ax.plot(xs, ys, marker="o")
    for x,y in zip(xs,ys):
        ax.text(x, y+0.03, f"{y:.2f}", ha="center")
    ax.set_ylim(0,1.05)

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

# ----------------------------
# Figure 3/4: Sample grids
# ----------------------------
def fig_sample_grid(samples, title, out):
    # samples: (K, R, T)
    K = samples.shape[0]
    cols = 2
    rows = int(np.ceil(K/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.6*rows), dpi=200)
    axes = np.array(axes).reshape(rows, cols)
    fig.suptitle(title)

    vmin = np.percentile(samples, 1)
    vmax = np.percentile(samples, 99)

    for i in range(rows*cols):
        ax = axes[i//cols, i%cols]
        if i < K:
            im = ax.imshow(samples[i], aspect="auto", vmin=vmin, vmax=vmax)
            ax.set_title(f"sample {i+1}")
            ax.set_xlabel("time")
            ax.set_ylabel("ROI")
        else:
            ax.axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

# ----------------------------
# Figure: Distribution comparisons
# ----------------------------
def fig_distribution_compare(real_all, gen_base, gen_aug, out="fig_distribution_compare.png"):
    # Flatten & clip to real p01/p99
    lo = np.percentile(real_all, 1)
    hi = np.percentile(real_all, 99)

    r = flatten_clip(real_all, lo, hi)
    b = flatten_clip(gen_base,  lo, hi)
    a = flatten_clip(gen_aug,   lo, hi)

    fig = plt.figure(figsize=(10,7), dpi=200)

    # top histogram
    ax1 = plt.subplot2grid((2,2), (0,0), colspan=2)
    ax1.set_title("Value distributions (clipped to real p01/p99)")
    ax1.hist(r, bins=60, density=True, histtype="step", label="REAL")
    ax1.hist(b, bins=60, density=True, histtype="step", label="GEN BASE")
    ax1.hist(a, bins=60, density=True, histtype="step", label="GEN AUG")
    ax1.set_xlabel("value")
    ax1.set_ylabel("density")
    ax1.legend()

    # ROI mean scatter
    ax2 = plt.subplot2grid((2,2), (1,0))
    rm, rs = roi_stats(real_all)
    bm, bs = roi_stats(gen_base)
    am, a_s = roi_stats(gen_aug)
    ax2.set_title("ROI mean: real vs generated")
    ax2.scatter(rm, bm, s=8, label="BASE")
    ax2.scatter(rm, am, s=8, label="AUG")
    mn = min(rm.min(), bm.min(), am.min())
    mx = max(rm.max(), bm.max(), am.max())
    ax2.plot([mn,mx],[mn,mx], linestyle="--")
    ax2.set_xlabel("real ROI mean")
    ax2.set_ylabel("generated ROI mean")
    ax2.legend()

    # ROI std scatter
    ax3 = plt.subplot2grid((2,2), (1,1))
    ax3.set_title("ROI std: real vs generated")
    ax3.scatter(rs, bs, s=8, label="BASE")
    ax3.scatter(rs, a_s, s=8, label="AUG")
    mn = min(rs.min(), bs.min(), a_s.min())
    mx = max(rs.max(), bs.max(), a_s.max())
    ax3.plot([mn,mx],[mn,mx], linestyle="--")
    ax3.set_xlabel("real ROI std")
    ax3.set_ylabel("generated ROI std")
    ax3.legend()

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

# ----------------------------
# Figure: Temporal structure (PSD + autocorr)
# ----------------------------
def fig_temporal_structure(real_all, gen_base, gen_aug, out="fig_temporal_structure.png", max_lag=40):
    psd_r = avg_psd(real_all)
    psd_b = avg_psd(gen_base)
    psd_a = avg_psd(gen_aug)

    ac_r = avg_autocorr(real_all, max_lag=max_lag)
    ac_b = avg_autocorr(gen_base, max_lag=max_lag)
    ac_a = avg_autocorr(gen_aug, max_lag=max_lag)

    fig, axes = plt.subplots(2,1, figsize=(10,7), dpi=200)

    axes[0].set_title("Average PSD over time (rFFT index frequency)")
    axes[0].plot(psd_r, label="REAL")
    axes[0].plot(psd_b, label="GEN BASE")
    axes[0].plot(psd_a, label="GEN AUG")
    axes[0].set_xlabel("frequency index")
    axes[0].set_ylabel("power")
    axes[0].legend()

    axes[1].set_title("Average autocorrelation over time")
    axes[1].plot(np.arange(len(ac_r)), ac_r, label="REAL")
    axes[1].plot(np.arange(len(ac_b)), ac_b, label="GEN BASE")
    axes[1].plot(np.arange(len(ac_a)), ac_a, label="GEN AUG")
    axes[1].set_xlabel("lag")
    axes[1].set_ylabel("autocorr")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    # Adjust these if needed
    health = np.load("health_121.npy")
    schz   = np.load("schz_27.npy")
    adhd   = np.load("adhd_40.npy")
    bd     = np.load("bd_49.npy")

    real_all = np.concatenate([health, schz, adhd, bd], axis=0)

    # expected sample outputs (change if your filenames differ)
    base_samples = load_first_existing([
        os.path.join("out_base", "final_samples_grid_2perclass.npy"),
        "final_samples_grid_2perclass.npy",
    ])
    aug_samples = load_first_existing([
        os.path.join("out_aug", "final_samples_grid_2perclass.npy"),
        "out_aug_final_samples_grid_2perclass.npy",
    ])

    # For distribution/temporal plots, we want generated arrays (N,R,T)
    # Here we just use the available sample grids if that's what you saved.
    # If you saved larger generated sets, point to them here.
    if base_samples is None or aug_samples is None:
        raise FileNotFoundError("Could not find generated sample .npy files for BASE/AUG.")

    # Make all figures
    fig_pipeline("fig_pipeline.png")
    fig_curriculum(T=200, out="fig_curriculum.png", ema_loss_t_path=None)

    fig_sample_grid(base_samples, "BASE samples (ROI×time)", "fig_samples_base.png")
    fig_sample_grid(aug_samples,  "AUG samples (ROI×time)",  "fig_samples_aug.png")

    fig_distribution_compare(real_all, base_samples, aug_samples, out="fig_distribution_compare.png")
    fig_temporal_structure(real_all, base_samples, aug_samples, out="fig_temporal_structure.png", max_lag=40)

    print("Saved: fig_pipeline.png, fig_curriculum.png, fig_samples_base.png, fig_samples_aug.png, fig_distribution_compare.png, fig_temporal_structure.png")
