import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Events:
    address: int
    top: int
    impact: int
    finish: int


def _nan_safe_smooth(x: np.ndarray, k: int = 11) -> np.ndarray:
    """Moving average ignoring NaNs."""
    if k < 3:
        return x
    k = int(k) | 1  # odd
    half = k // 2
    y = x.copy().astype(np.float32)
    out = np.full_like(y, np.nan, dtype=np.float32)

    for i in range(len(y)):
        a = max(0, i - half)
        b = min(len(y), i + half + 1)
        window = y[a:b]
        window = window[~np.isnan(window)]
        if window.size:
            out[i] = float(window.mean())
    return out


def _velocity(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Finite difference velocity; returns NaN where insufficient data."""
    v = np.full_like(x, np.nan, dtype=np.float32)
    dt = np.diff(t)
    dx = np.diff(x)
    good = (dt > 0) & ~np.isnan(dx)
    v[1:][good] = (dx[good] / dt[good]).astype(np.float32)
    return v


def detect_events(npz_path: Path, joint: str = "LEFT_WRIST") -> Events:
    data = np.load(npz_path, allow_pickle=True)
    t = data["t"].astype(np.float32)
    xy = data["xy"].astype(np.float32)
    conf = data["conf"].astype(np.float32)
    names = [str(n) for n in data["joint_names"]]

    if joint not in names:
        raise ValueError(f"Unknown joint '{joint}'. Try one of: {names[:10]} ...")

    j = names.index(joint)
    x = xy[:, j, 0]
    y = xy[:, j, 1]
    c = conf[:, j]

    # Mask very low confidence frames
    mask = c < 0.2
    x = x.copy()
    y = y.copy()
    x[mask] = np.nan
    y[mask] = np.nan

    # Smooth signals
    xs = _nan_safe_smooth(x, k=11)
    ys = _nan_safe_smooth(y, k=11)

    # Speed proxy (pixel/s)
    vx = _velocity(xs, t)
    vy = _velocity(ys, t)
    speed = np.sqrt(vx * vx + vy * vy)
    speed = _nan_safe_smooth(speed, k=9)

    # ---- Heuristics ----
    # Address: first sustained low-speed region
    low = np.nanpercentile(speed, 20) if np.isfinite(speed).any() else 0.0
    low_thr = max(30.0, float(low) * 1.5)  # px/s
    low_mask = np.isfinite(speed) & (speed < low_thr)
    address = int(np.argmax(low_mask)) if low_mask.any() else 0

    # Top: local maximum in wrist height during early/mid swing.
    # In image coords, smaller y is higher on the screen.
    # We'll search after address, before the "fast" downswing.
    start = address
    end = len(t)

    # Find rough "impact zone" as the largest speed peak after mid swing
    # (this is robust enough for now).
    if np.isfinite(speed).any():
        impact = int(np.nanargmax(speed))
    else:
        impact = int(len(t) * 0.6)

    # Ensure impact after address
    impact = max(impact, address + 5)

    # Top is the minimum y (highest point) between address and impact
    seg_y = ys[start:impact]
    if np.isfinite(seg_y).any():
        top = start + int(np.nanargmin(seg_y))
    else:
        top = start + max(1, (impact - start) // 2)

    # Finish: last sustained low-speed region after impact
    post = speed[impact:]
    if np.isfinite(post).any():
        post_thr = max(60.0, float(np.nanpercentile(post, 25)) * 1.8)
        post_low = np.isfinite(post) & (post < post_thr)
        # Find the first index where low-speed stays low for a short run
        run = 15  # ~0.25s at 60fps
        finish = len(t) - 1
        for k in range(len(post_low) - run):
            if post_low[k:k + run].all():
                finish = impact + k
                break
    else:
        finish = min(len(t) - 1, impact + 30)

    # Guard ordering
    top = max(top, address + 1)
    impact = max(impact, top + 1)
    finish = max(finish, impact + 1)
    finish = min(finish, len(t) - 1)

    return Events(address=address, top=top, impact=impact, finish=finish)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path)
    p.add_argument("--joint", type=str, default="LEFT_WRIST")
    p.add_argument("--out", type=Path, default=None, help="Optional: save events to .npz/.json later")
    args = p.parse_args()

    ev = detect_events(args.npz, joint=args.joint)
    print(f"{args.npz.name}")
    print(f"  address: {ev.address}")
    print(f"  top:     {ev.top}")
    print(f"  impact:  {ev.impact}")
    print(f"  finish:  {ev.finish}")


if __name__ == "__main__":
    main()
