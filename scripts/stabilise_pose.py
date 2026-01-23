import argparse
from pathlib import Path
import numpy as np


def interp_nans_1d(x: np.ndarray) -> np.ndarray:
    """Linear interpolate NaNs in a 1D array (leaves leading/trailing NaNs)."""
    x = x.astype(np.float32)
    n = len(x)
    idx = np.arange(n)
    good = np.isfinite(x)
    if good.sum() < 2:
        return x
    x2 = x.copy()
    x2[~good] = np.interp(idx[~good], idx[good], x[good])
    return x2


def smooth_1d(x: np.ndarray, k: int = 9) -> np.ndarray:
    """Simple moving average (odd k), assumes no NaNs."""
    k = int(k) | 1
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    w = np.ones(k, dtype=np.float32) / k
    return np.convolve(xp, w, mode="valid").astype(np.float32)


def stabilise(npz_in: Path, npz_out: Path, window: int = 9):
    d = np.load(npz_in, allow_pickle=True)

    canon = d["canon"].astype(np.float32)  # (T,33,dim)
    conf = d["conf"].astype(np.float32)
    events = d["events"].astype(int)
    a, top, imp, fin = events.tolist()

    T, J, D = canon.shape

    canon_stable = canon.copy()

    # Work only inside the swing window; keep outside as-is
    sl = slice(a, fin + 1)

    for j in range(J):
        # If confidence is super low, treat as missing
        c = conf[sl, j]
        for dim in range(D):
            x = canon[sl, j, dim].copy()
            x[c < 0.2] = np.nan

            x = interp_nans_1d(x)
            # After interpolation, there should be fewer NaNs; smooth finite part
            if np.isfinite(x).sum() > window:
                x = smooth_1d(x, k=window)

            canon_stable[sl, j, dim] = x

    out = {k: d[k] for k in d.files}
    out["canon_stable"] = canon_stable.astype(np.float32)
    out["stabilise_notes"] = np.array([f"interp NaNs (conf<0.2), smooth window={window}"])
    npz_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_out, **out)
    print(f"Saved stabilised pose: {npz_out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_npz", type=Path, required=True)
    p.add_argument("--out_npz", type=Path, required=True)
    p.add_argument("--window", type=int, default=9)
    args = p.parse_args()
    stabilise(args.in_npz, args.out_npz, window=args.window)
