import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def wrist_trail(npz_path: Path, joint: str = "LEFT_WRIST", use_world: bool = True, out_png: Path | None = None):
    data = np.load(npz_path, allow_pickle=True)
    names = [str(n) for n in data["joint_names"]]
    if joint not in names:
        raise ValueError(f"Unknown joint '{joint}'")

    j = names.index(joint)
    phase = data["phase"].astype(np.float32)
    conf = data["conf"][:, j].astype(np.float32)

    if use_world and "world_xyz" in data.files:
        xyz = data["world_xyz"][:, j, :]  # (T, 3)
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        # Drop NaNs + low confidence
        good = np.isfinite(phase) & np.isfinite(x) & (conf >= 0.2)
        x, y, z, phase = x[good], y[good], z[good], phase[good]

        plt.figure()
        sc = plt.scatter(x, z, c=phase, s=10)  # top-down-ish: x vs z
        plt.xlabel("x (world)")
        plt.ylabel("z (world)")
        plt.title(f"{npz_path.name}: {joint} trail (phase-coloured, world)")
        plt.colorbar(sc, label="phase")
        plt.grid(True)

    else:
        xy = data["xy"][:, j, :]
        x, y = xy[:, 0], xy[:, 1]
        good = np.isfinite(phase) & np.isfinite(x) & (conf >= 0.2)
        x, y, phase = x[good], y[good], phase[good]
    
    events = data["events"]  # [address, top, impact, finish]
    a, top, imp, fin = [int(x) for x in events]
    sl = slice(a, fin + 1)

    phase = phase[sl]
    conf = conf[sl]
    if use_world and "world_xyz" in data.files:
        xyz = data["world_xyz"][sl, j, :]
    else:
        xy = data["xy"][sl, j, :]

        plt.figure()
        sc = plt.scatter(x, y, c=phase, s=10)
        plt.gca().invert_yaxis()  # image coords
        plt.xlabel("x (px)")
        plt.ylabel("y (px)")
        plt.title(f"{npz_path.name}: {joint} trail (phase-coloured, image)")
        plt.colorbar(sc, label="phase")
        plt.grid(True)

    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        print(f"Saved: {out_png}")

    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path)
    p.add_argument("--joint", type=str, default="LEFT_WRIST")
    p.add_argument("--use_world", action="store_true")
    p.add_argument("--out_png", type=Path, default=None)
    args = p.parse_args()

    wrist_trail(args.npz, joint=args.joint, use_world=args.use_world, out_png=args.out_png)
