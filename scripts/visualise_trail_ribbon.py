import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def trail_ribbon(npz_path: Path, joint="LEFT_WRIST", out_png: Path | None = None):
    d = np.load(npz_path, allow_pickle=True)
    names = [str(n) for n in d["joint_names"]]
    j = names.index(joint)

    phase = d["phase"].astype(np.float32)
    events = d["events"].astype(int)
    a, top, imp, fin = [int(x) for x in events]
    sl = slice(a, fin + 1)

    conf = d["conf"][sl, j].astype(np.float32)

    if "canon" in d.files:
        P = d["canon"][sl, j, :]  # (T,dim)
        x, y = P[:, 0], P[:, -1]  # use x vs z if dim=3 (index -1)
        title = f"{npz_path.name}: {joint} ribbon (canonical)"
        xlabel, ylabel = "x (canon)", "z/y (canon)"
    else:
        # fallback: world
        P = d["world_xyz"][sl, j, :]
        x, y = P[:, 0], P[:, 2]
        title = f"{npz_path.name}: {joint} ribbon (world)"
        xlabel, ylabel = "x (world)", "z (world)"

    phase = phase[sl]

    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(phase) & (conf >= 0.2)
    x, y, phase, conf = x[good], y[good], phase[good], conf[good]

    plt.figure()
    # draw short segments with alpha driven by confidence
    for i in range(len(x) - 1):
        apha = float(np.clip(conf[i], 0.15, 1.0))
        plt.plot([x[i], x[i + 1]], [y[i], y[i + 1]], alpha=apha)

    # overlay phase points (for colour reference)
    sc = plt.scatter(x, y, c=phase, s=8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.colorbar(sc, label="phase")

    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_png, dpi=220, bbox_inches="tight")
        print(f"Saved: {out_png}")

    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path)
    p.add_argument("--joint", type=str, default="LEFT_WRIST")
    p.add_argument("--out_png", type=Path, default=None)
    args = p.parse_args()
    trail_ribbon(args.npz, joint=args.joint, out_png=args.out_png)
