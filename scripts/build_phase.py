import argparse
from pathlib import Path
import numpy as np

from detect_events import detect_events


def build_phase(npz_path: Path, joint: str, out_path: Path):
    data = np.load(npz_path, allow_pickle=True)
    t = data["t"]
    T = len(t)

    ev = detect_events(npz_path, joint=joint)

    phase = np.full((T,), np.nan, dtype=np.float32)

    # Address -> Top : 0.0 -> 0.5
    a, top, imp, fin = ev.address, ev.top, ev.impact, ev.finish
    phase[a:top + 1] = np.linspace(0.0, 0.5, top - a + 1, dtype=np.float32)

    # Top -> Impact : 0.5 -> 1.0
    phase[top:imp + 1] = np.linspace(0.5, 1.0, imp - top + 1, dtype=np.float32)

    # Impact -> Finish : 1.0 -> 1.2
    phase[imp:fin + 1] = np.linspace(1.0, 1.2, fin - imp + 1, dtype=np.float32)

    # Save a copy of original plus phase
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **{k: data[k] for k in data.files}, phase=phase,
                        events=np.array([a, top, imp, fin], dtype=np.int32),
                        phase_notes=np.array(["address=0.0", "top=0.5", "impact=1.0", "finish=1.2"]))

    print(f"Saved phased pose to: {out_path}")
    print(f"Events (frames): address={a}, top={top}, impact={imp}, finish={fin}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_npz", type=Path, required=True)
    p.add_argument("--out_npz", type=Path, required=True)
    p.add_argument("--joint", type=str, default="LEFT_WRIST")
    args = p.parse_args()
    build_phase(args.in_npz, args.joint, args.out_npz)
