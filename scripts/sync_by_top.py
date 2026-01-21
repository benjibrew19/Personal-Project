import argparse
from pathlib import Path
import numpy as np


def load_events(npz_path: Path, joint: str = "LEFT_WRIST"):
    # Import locally to avoid circulars if you reorganise later
    from detect_events import detect_events
    return detect_events(npz_path, joint=joint)


def save_synced(front_npz: Path, dtl_npz: Path, out_npz: Path, joint: str = "LEFT_WRIST"):
    f = np.load(front_npz, allow_pickle=True)
    d = np.load(dtl_npz, allow_pickle=True)

    fe = load_events(front_npz, joint=joint)
    de = load_events(dtl_npz, joint=joint)

    # Offset in frames: shift DTL to match FRONT at TOP
    offset = fe.top - de.top

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        front_path=str(front_npz),
        dtl_path=str(dtl_npz),
        frame_offset=int(offset),
        front_events=np.array([fe.address, fe.top, fe.impact, fe.finish], dtype=np.int32),
        dtl_events=np.array([de.address, de.top, de.impact, de.finish], dtype=np.int32),
        joint=joint,
    )

    print(f"Saved sync to: {out_npz}")
    print(f"Frame offset (apply to DTL): {offset}  (positive => DTL lags, shift it forward)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--front", type=Path, required=True)
    p.add_argument("--dtl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--joint", type=str, default="LEFT_WRIST")
    args = p.parse_args()
    save_synced(args.front, args.dtl, args.out, joint=args.joint)
