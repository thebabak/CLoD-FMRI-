import os
import json
import glob
import argparse
import numpy as np

def _safe_load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _format_shape(arr: np.ndarray) -> str:
    return str(tuple(arr.shape))

def _as_3d(x: np.ndarray) -> np.ndarray:
    """
    Ensure shape is (N,H,W) for per-sample stats.
    Accepts:
      (H,W) -> (1,H,W)
      (N,H,W) -> as is
      (N,1,H,W) -> squeeze channel
    """
    if x.ndim == 2:
        return x[None, ...]
    if x.ndim == 3:
        return x
    if x.ndim == 4 and x.shape[1] == 1:
        return x[:, 0, :, :]
    raise ValueError(f"Unsupported array shape: {x.shape}")

def _bad_mask_per_sample(x3: np.ndarray) -> np.ndarray:
    """
    Mark sample as bad if:
      - any NaN/Inf
      - or std == 0 (constant)
    """
    finite = np.isfinite(x3).all(axis=(1, 2))
    std = np.std(np.where(np.isfinite(x3), x3, 0.0), axis=(1, 2))
    nonconstant = std > 1e-12
    good = finite & nonconstant
    return ~good

def _stats_over_finite(x: np.ndarray):
    xf = x[np.isfinite(x)]
    if xf.size == 0:
        return dict(mean=np.nan, std=np.nan, min=np.nan, max=np.nan, p01=np.nan, p99=np.nan)
    return dict(
        mean=float(np.mean(xf)),
        std=float(np.std(xf)),
        min=float(np.min(xf)),
        max=float(np.max(xf)),
        p01=float(np.quantile(xf, 0.01)),
        p99=float(np.quantile(xf, 0.99)),
    )

def _history_metrics(run_dir: str):
    """
    Map to your table style:
      final_loss      -> last val_mse
      final_loss_main -> last train_mse
      final_loss_cons -> best_val (from ckpt if exists, else min val_mse)
      epochs_logged   -> len(train_mse)
    """
    hist = _safe_load_json(os.path.join(run_dir, "training_history.json")) or {}
    tr = hist.get("train_mse", [])
    va = hist.get("val_mse", [])

    final_train = float(tr[-1]) if len(tr) else np.nan
    final_val = float(va[-1]) if len(va) else np.nan
    epochs_logged = int(len(tr)) if len(tr) else 0

    best_val = np.nan
    ckpt_path = os.path.join(run_dir, "clod_fmri.pt")
    if os.path.exists(ckpt_path):
        # checkpoint is a torch file, but we don't want torch dependency here;
        # we can still approximate best_val as min(val_mse) from history.
        pass
    if len(va):
        best_val = float(np.min(va))

    return dict(
        final_loss=final_val,
        final_loss_main=final_train,
        final_loss_cons=best_val,
        epochs_logged=epochs_logged,
    )

def _row_for_array(group: str, name: str, arr: np.ndarray, extra_metrics: dict):
    x3 = _as_3d(arr)
    bad = _bad_mask_per_sample(x3)
    bad_pct = 100.0 * float(np.mean(bad)) if x3.shape[0] else np.nan

    s = _stats_over_finite(arr)

    row = dict(
        group=group,
        name=name,
        N_images=int(x3.shape[0]),
        shape=_format_shape(arr),
        bad_pct=float(bad_pct),
        mean=s["mean"],
        std=s["std"],
        min=s["min"],
        max=s["max"],
        p01=s["p01"],
        p99=s["p99"],
    )
    row.update(extra_metrics)
    return row

def _find_sample_npys(run_dir: str):
    """
    Collect sample files in run_dir:
      - final_samples_grid_*.npy (from --make_image_after_train)
      - samples_*.npy (from sample mode)
      - sample_epoch_*.npy / sample_final.npy (if you have them)
    """
    patterns = [
        os.path.join(run_dir, "final_samples_grid_*perclass.npy"),
        os.path.join(run_dir, "samples_*.npy"),
        os.path.join(run_dir, "sample_epoch_*.npy"),
        os.path.join(run_dir, "sample_final.npy"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    # de-dup + sort
    files = sorted(list(dict.fromkeys(files)))
    return files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--health", required=True)
    ap.add_argument("--schz", required=True)
    ap.add_argument("--adhd", required=True)
    ap.add_argument("--bd", required=True)

    ap.add_argument("--base_dir", default="out_base")
    ap.add_argument("--aug_dir", default="out_aug")

    ap.add_argument("--save_csv", default="")
    args = ap.parse_args()

    rows = []

    # ---- REAL (original files) ----
    real_metrics = {"final_loss": np.nan, "final_loss_main": np.nan, "final_loss_cons": np.nan, "epochs_logged": 0}
    for label, path in [("adhd", args.adhd), ("bd", args.bd), ("health", args.health), ("schz", args.schz)]:
        X = np.load(path)
        rows.append(_row_for_array("REAL_ORIGINAL", label, X, real_metrics))

    # ---- GENERATED from BASE run dir ----
    base_hist = _history_metrics(args.base_dir)
    for f in _find_sample_npys(args.base_dir):
        try:
            X = np.load(f)
            rows.append(_row_for_array("GENERATED_SAMPLE_BASE", os.path.basename(f), X, base_hist))
        except Exception as e:
            rows.append(dict(group="GENERATED_SAMPLE_BASE", name=os.path.basename(f), error=str(e)))

    # ---- GENERATED from AUG run dir ----
    aug_hist = _history_metrics(args.aug_dir)
    for f in _find_sample_npys(args.aug_dir):
        try:
            X = np.load(f)
            rows.append(_row_for_array("GENERATED_SAMPLE_AUG", os.path.basename(f), X, aug_hist))
        except Exception as e:
            rows.append(dict(group="GENERATED_SAMPLE_AUG", name=os.path.basename(f), error=str(e)))

    # ---- Print like your table ----
    # Use pandas if available for pretty formatting; otherwise simple print.
    try:
        import pandas as pd
        df = pd.DataFrame(rows)

        # Keep column order similar to your example
        col_order = [
            "group","name","N_images","shape","bad_pct",
            "mean","std","min","max","p01","p99",
            "final_loss","final_loss_main","final_loss_cons","epochs_logged"
        ]
        # Some rows might have "error"
        cols = [c for c in col_order if c in df.columns] + [c for c in df.columns if c not in col_order]
        df = df[cols]

        print("\n=== REAL vs GENERATED (summary) ===")
        print(df.to_string(index=False))

        if args.save_csv:
            df.to_csv(args.save_csv, index=False)
            print("\nSaved CSV:", args.save_csv)

    except ImportError:
        print("\n=== REAL vs GENERATED (summary) ===")
        for r in rows:
            print(r)

if __name__ == "__main__":
    main()

'''
From your project folder:

python compare_fmri_samples.py `
  --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy `
  --base_dir out_base --aug_dir out_aug


Optional CSV output:

python compare_fmri_samples.py `
  --health health_121.npy --schz schz_27.npy --adhd adhd_40.npy --bd bd_49.npy `
  --base_dir out_base --aug_dir out_aug --save_csv compare_summary.csv
  '''