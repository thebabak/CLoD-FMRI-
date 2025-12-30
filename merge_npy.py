import argparse
import numpy as np
import os

def load_group(path: str, label: int):
    X = np.load(path).astype(np.float32)
    if X.ndim != 3 or X.shape[1:] != (116, 152):
        raise ValueError(f"{path} must be (N,116,152). Got {X.shape}")
    y = np.full((X.shape[0],), label, dtype=np.int64)
    return X, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--health", required=True)
    ap.add_argument("--schz", required=True)
    ap.add_argument("--adhd", required=True)
    ap.add_argument("--bd", required=True)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--prefix", default="fmri_all")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    Xh, yh = load_group(args.health, 0)
    Xs, ys = load_group(args.schz, 1)
    Xa, ya = load_group(args.adhd, 2)
    Xb, yb = load_group(args.bd, 3)

    X = np.concatenate([Xh, Xs, Xa, Xb], axis=0)
    y = np.concatenate([yh, ys, ya, yb], axis=0)

    X_path = os.path.join(args.outdir, f"{args.prefix}_X.npy")
    y_path = os.path.join(args.outdir, f"{args.prefix}_y.npy")

    np.save(X_path, X)
    np.save(y_path, y)

    print("Saved:", X_path, X.shape, X.dtype)
    print("Saved:", y_path, y.shape, y.dtype)
    print("Label map: 0=Healthy, 1=Schz, 2=ADHD, 3=BD")

if __name__ == "__main__":
    main()

#python merge_npy.py --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy --outdir . --prefix fmri_all
