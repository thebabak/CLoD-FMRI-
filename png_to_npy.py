import argparse
import os
import glob
import numpy as np
from PIL import Image

def folder_to_npy(folder, out_path, size=(152, 116)):  # PIL uses (W,H)
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if len(files) == 0:
        raise FileNotFoundError(f"No PNG files found in: {folder}")

    X = []
    for fp in files:
        img = Image.open(fp).convert("L")      # grayscale
        img = img.resize(size, Image.BILINEAR) # (W,H) = (152,116)
        arr = np.array(img, dtype=np.float32)  # (116,152)
        arr = arr / 255.0                      # normalize to 0..1
        X.append(arr)

    X = np.stack(X, axis=0).astype(np.float32)  # (N,116,152)
    np.save(out_path, X)
    print("Saved:", out_path, X.shape, X.dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True, help="root folder containing Healthy/Schz/ADHD/BD subfolders")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--prefix", default="from_png")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    mapping = ["Healthy", "Schz", "ADHD", "BD"]
    for name in mapping:
        folder = os.path.join(args.img_root, name)
        out_path = os.path.join(args.outdir, f"{args.prefix}_{name}.npy")
        folder_to_npy(folder, out_path)

if __name__ == "__main__":
    main()
