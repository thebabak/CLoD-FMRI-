# make_fig_curriculum.py
# Creates paper_figs/fig_curriculum.png (C1 + C2 + C3)

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def timestep_windows(T=200):
    # Stage -> (lo, hi) exactly like your paper
    return {
        1: (int(0.75 * T), T),
        2: (int(0.50 * T), T),
        3: (0, T),
        4: (0, int(0.50 * T)),
    }


def plot_curriculum(out_png, T=200, ema_path=None):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), dpi=200)

    # -------------------------
    # C1: timestep windows
    # -------------------------
    ax = axes[0]
    windows = timestep_windows(T)

    # draw stage bars (stage 4 on top, stage 1 bottom like your screenshot)
    for stage in [4, 3, 2, 1]:
        lo, hi = windows[stage]
        ax.barh(stage, hi - lo, left=lo, height=0.55)
        ax.text((lo + hi) / 2, stage + 0.12, f"[{lo/T:.2f}T, {hi/T:.2f}T)", ha="center", va="bottom", fontsize=9)

    ax.set_title("C1: Timestep (Noise) Curriculum Windows")
    ax.set_xlabel("timestep t")
    ax.set_ylabel("stage")
    ax.set_xlim(0, T)
    ax.set_yticks([1, 2, 3, 4])

    # -------------------------
    # C2: EMA loss per timestep
    # -------------------------
    ax = axes[1]
    ax.set_title("C2: Denoising Difficulty (EMA loss per timestep) — optional")
    ax.set_xlabel("timestep t")
    ax.set_ylabel("EMA loss")

    if ema_path is not None and os.path.isfile(ema_path):
        ema = np.load(ema_path).astype(np.float32)  # shape (T,)
        ema = ema[:T]
        ax.plot(np.arange(len(ema)), ema, linewidth=1.5)
        ax.set_xlim(0, T - 1)

        # show easy/medium/hard quantiles (optional but nice)
        q33, q66 = np.quantile(ema[ema > 0], [0.33, 0.66]) if np.any(ema > 0) else (None, None)
        if q33 is not None:
            ax.axhline(q33, linestyle="--", linewidth=1)
            ax.axhline(q66, linestyle="--", linewidth=1)
            ax.text(T * 0.02, q33, "q33", va="bottom", fontsize=9)
            ax.text(T * 0.02, q66, "q66", va="bottom", fontsize=9)
    else:
        ax.text(
            0.5, 0.5,
            "No ema_loss_t.npy found.\n"
            "Run training first (it saves out_base/ema_loss_t.npy).",
            ha="center", va="center", transform=ax.transAxes
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    # -------------------------
    # C3: subject fraction per stage
    # -------------------------
    ax = axes[2]
    stages = np.array([1, 2, 3, 4])
    fracs = np.array([0.25, 0.50, 0.75, 1.00])

    ax.plot(stages, fracs, marker="o")
    for s, f in zip(stages, fracs):
        ax.text(s, f + 0.03, f"{f:.2f}", ha="center")

    ax.set_title("C3: Subject Curriculum (fraction of easiest subjects used per stage)")
    ax.set_xlabel("stage")
    ax.set_ylabel("fraction of train subjects")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)
    print(f"Saved: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--run_dir", type=str, default="out_base",
                    help="Folder that contains ema_loss_t.npy (out_base or out_aug)")
    ap.add_argument("--out", type=str, default=os.path.join("paper_figs", "fig_curriculum.png"))
    args = ap.parse_args()

    ema_path = os.path.join(args.run_dir, "ema_loss_t.npy")
    plot_curriculum(args.out, T=args.T, ema_path=ema_path)


if __name__ == "__main__":
    main()
