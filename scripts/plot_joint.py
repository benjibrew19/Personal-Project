import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_joint(npz_path: Path, joint: str) -> None:
    data = np.load(npz_path, allow_pickle=True)
    t = data["t"]
    xy = data["xy"]          # (T, 33, 2)
    conf = data["conf"]      # (T, 33)
    names = [str(n) for n in data["joint_names"]]

    if joint not in names:
        raise ValueError(f"Unknown joint '{joint}'. Available include: {names[:5]} ...")

    j = names.index(joint)
    x = xy[:, j, 0]
    y = xy[:, j, 1]
    c = conf[:, j]

    fig = plt.figure()
    plt.plot(t, y, label=f"{joint} y (px)")
    plt.xlabel("time (s)")
    plt.ylabel("y (px)")
    plt.title(f"{npz_path.name}: {joint}")
    plt.grid(True)

    # Optional: show confidence on a second axis
    ax = plt.gca()
    ax2 = ax.twinx()
    ax2.plot(t, c, linestyle="--", label="confidence")
    ax2.set_ylabel("confidence")

    # Combine legends
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc="best")

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    parser.add_argument("--joint", type=str, required=True)
    args = parser.parse_args()
    plot_joint(args.npz, args.joint)
