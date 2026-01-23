import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from limb_definitions import SKELETON


def animate(pose_npz: Path, video_path: Path, fps_override: float | None = None):
    d = np.load(pose_npz, allow_pickle=True)
    names = [str(n) for n in d["joint_names"]]

    # Prefer stabilised canonical coords if present
    if "canon_stable" in d.files:
        canon = d["canon_stable"]
    else:
        canon = d["canon"]

    phase = d["phase"].astype(np.float32)
    conf = d["conf"].astype(np.float32)
    a, top, imp, fin = d["events"].astype(int)

    # Determine which plane to draw (canon can be 2D or 3D)
    if canon.shape[-1] == 3:
        # For face-on, start with x vs y. If it looks wrong, try x vs z by swapping Y_IDX to 2.
        X_IDX, Y_IDX = 0, 1
    else:
        X_IDX, Y_IDX = 0, 1

    def jidx(jname: str) -> int:
        return names.index(jname)

    # Preload video frames for the swing window to avoid stutter
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    if fps_override is not None and fps_override > 0:
        vid_fps = fps_override
    if not vid_fps or vid_fps <= 0:
        vid_fps = 60.0

    # Skip frames until address
    for _ in range(int(a)):
        cap.read()

    frames_rgb: list[np.ndarray] = []
    for _ in range(int(a), int(fin)):
        ret, bgr = cap.read()
        if not ret:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    if len(frames_rgb) == 0:
        raise RuntimeError("No video frames loaded for the swing window. Check events/video path.")

    # Clamp fin to available frames in both pose and video
    fin_eff = min(fin, a + len(frames_rgb) - 1, canon.shape[0] - 1)
    if fin_eff <= a + 2:
        raise RuntimeError("Swing window too small after clamping. Check events detection.")

    # Compute robust axis limits from pose data in swing window
    P = canon[a:fin_eff + 1, :, :]
    x_all = P[..., X_IDX].reshape(-1)
    y_all = P[..., Y_IDX].reshape(-1)
    good = np.isfinite(x_all) & np.isfinite(y_all)

    if good.any():
        xmin, xmax = np.percentile(x_all[good], [2, 98])
        ymin, ymax = np.percentile(y_all[good], [2, 98])
        pad_x = 0.18 * (xmax - xmin + 1e-6)
        pad_y = 0.18 * (ymax - ymin + 1e-6)
        xlim = (xmin - pad_x, xmax + pad_x)
        ylim = (ymin - pad_y, ymax + pad_y)
    else:
        xlim = (-1.2, 1.2)
        ylim = (-1.2, 1.2)

    # ---- Figure + styling (make it look good) ----
    fig, (ax_vid, ax_pose) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.patch.set_facecolor("#0b0f14")

    # Left: video
    ax_vid.set_facecolor("#0b0f14")
    ax_vid.axis("off")
    img = ax_vid.imshow(frames_rgb[0])

    # Right: kinematic map
    ax_pose.set_facecolor("#0b0f14")
    ax_pose.set_aspect("equal")
    ax_pose.set_xlim(*xlim)
    ax_pose.set_ylim(*ylim)
    ax_pose.invert_yaxis()  # makes it feel upright for most coordinate conventions
    ax_pose.grid(False)
    ax_pose.set_title("Canonical kinematic map (phase-coloured)", color=(1, 1, 1, 0.88))

    for spine in ax_pose.spines.values():
        spine.set_color((1, 1, 1, 0.12))
    ax_pose.tick_params(colors=(1, 1, 1, 0.35))

    # Skeleton lines
    lines = []
    for _ in SKELETON:
        ln, = ax_pose.plot([], [], lw=3, solid_capstyle="round")
        lines.append(ln)

    # Thicker torso lines (first 4 are torso-ish in our SKELETON definition)
    for i in range(min(4, len(lines))):
        lines[i].set_linewidth(5)

    # Joints as subtle points (single colour per frame, keep minimal)
    joint_scatter = ax_pose.scatter([], [], s=18)

    # Wrist markers + short trails
    lw_dot = ax_pose.scatter([], [], s=55)
    rw_dot = ax_pose.scatter([], [], s=55)

    trail_len = 18
    lw_trail, = ax_pose.plot([], [], lw=2, alpha=0.35, solid_capstyle="round")
    rw_trail, = ax_pose.plot([], [], lw=2, alpha=0.35, solid_capstyle="round")

    # Precompute indices we’ll use a lot
    lw_i = jidx("LEFT_WRIST")
    rw_i = jidx("RIGHT_WRIST")

    # For per-segment alpha (confidence), use min(conf endpoints)
    seg_indices = [(jidx(j1), jidx(j2)) for (j1, j2) in SKELETON]

    # ---- Update loop ----
    def update(k: int):
        # k is 0..(fin_eff-a)
        frame = a + k

        # Video
        img.set_data(frames_rgb[k])

        # Phase colour
        p = float(phase[frame])
        col = plt.cm.viridis(np.clip(p / 1.2, 0, 1))

        # Joint positions (for scatter)
        J = canon[frame, :, :]
        xs = J[:, X_IDX]
        ys = J[:, Y_IDX]
        joint_scatter.set_offsets(np.c_[xs, ys])
        joint_scatter.set_color([col])
        joint_scatter.set_alpha(0.35)

        # Skeleton segments
        for i, (i1, i2) in enumerate(seg_indices):
            p1 = canon[frame, i1, :]
            p2 = canon[frame, i2, :]

            if not np.all(np.isfinite(p1)) or not np.all(np.isfinite(p2)):
                lines[i].set_data([], [])
                continue

            c = float(min(conf[frame, i1], conf[frame, i2]))
            alpha = float(np.clip(c, 0.12, 1.0))

            lines[i].set_data([p1[X_IDX], p2[X_IDX]], [p1[Y_IDX], p2[Y_IDX]])
            lines[i].set_color(col)
            lines[i].set_alpha(alpha)

        # Wrist dots
        lw = canon[frame, lw_i, :]
        rw = canon[frame, rw_i, :]
        if np.all(np.isfinite(lw)):
            lw_dot.set_offsets([[lw[X_IDX], lw[Y_IDX]]])
            lw_dot.set_color([col])
            lw_dot.set_alpha(0.9)
        else:
            lw_dot.set_offsets([])

        if np.all(np.isfinite(rw)):
            rw_dot.set_offsets([[rw[X_IDX], rw[Y_IDX]]])
            rw_dot.set_color([col])
            rw_dot.set_alpha(0.9)
        else:
            rw_dot.set_offsets([])

        # Wrist trails (last N frames)
        f0 = max(a, frame - trail_len)
        lw_hist = canon[f0:frame + 1, lw_i, :]
        rw_hist = canon[f0:frame + 1, rw_i, :]

        # Filter out non-finite points for cleaner trails
        lw_good = np.isfinite(lw_hist[:, X_IDX]) & np.isfinite(lw_hist[:, Y_IDX])
        rw_good = np.isfinite(rw_hist[:, X_IDX]) & np.isfinite(rw_hist[:, Y_IDX])

        lw_trail.set_data(lw_hist[lw_good, X_IDX], lw_hist[lw_good, Y_IDX])
        rw_trail.set_data(rw_hist[rw_good, X_IDX], rw_hist[rw_good, Y_IDX])
        lw_trail.set_color(col)
        rw_trail.set_color(col)

        return lines + [img, joint_scatter, lw_dot, rw_dot, lw_trail, rw_trail]

    # Use video FPS for interval; cap to reasonable range
    interval_ms = 1000.0 / float(np.clip(vid_fps, 24.0, 120.0))

    ani = FuncAnimation(
        fig,
        update,
        frames=range(0, fin_eff - a + 1),
        interval=interval_ms,
        blit=False,
        repeat=True,
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pose", type=Path, required=True, help="Path to front_pose_*.npz (canon or canon_stable inside)")
    p.add_argument("--video", type=Path, required=True, help="Face-on video path")
    p.add_argument("--fps", type=float, default=None, help="Optional override for playback fps")
    args = p.parse_args()

    animate(args.pose, args.video, fps_override=args.fps)
