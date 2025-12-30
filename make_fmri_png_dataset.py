import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def save_one_png(x, out_path, cmap="viridis"):
    # robust normalization so PNG isn't washed out
    vmin = float(np.percentile(x, 2))
    vmax = float(np.percentile(x, 98))
    if abs(vmax - vmin) < 1e-8:
        vmin, vmax = float(x.min()), float(x.max())
        if abs(vmax - vmin) < 1e-8:
            vmax = vmin + 1.0

    plt.figure(figsize=(3.0, 2.2))
    plt.imshow(x, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()

def export_group(npy_path, class_name, outdir, max_n=None, cmap="viridis"):
    X = np.load(npy_path).astype(np.float32)  # (N,116,152)
    if X.ndim != 3:
        raise ValueError(f"{npy_path} must be (N,116,152). Got {X.shape}")

    cls_dir = os.path.join(outdir, class_name)
    ensure_dir(cls_dir)

    n = X.shape[0] if max_n is None else min(max_n, X.shape[0])
    for i in range(n):
        out_path = os.path.join(cls_dir, f"{class_name}_{i:04d}.png")
        save_one_png(X[i], out_path, cmap=cmap)

    print(f"Saved {n} images -> {cls_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--health", required=True)
    ap.add_argument("--schz", required=True)
    ap.add_argument("--adhd", required=True)
    ap.add_argument("--bd", required=True)
    ap.add_argument("--outdir", default="fmri_png")
    ap.add_argument("--max_n", type=int, default=None, help="limit samples per class")
    ap.add_argument("--cmap", default="viridis")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    export_group(args.health, "Healthy", args.outdir, args.max_n, args.cmap)
    export_group(args.schz,   "Schz",    args.outdir, args.max_n, args.cmap)
    export_group(args.adhd,   "ADHD",    args.outdir, args.max_n, args.cmap)
    export_group(args.bd,     "BD",      args.outdir, args.max_n, args.cmap)

if __name__ == "__main__":
    main()
#python make_fmri_png_dataset.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --outdir fmri_png