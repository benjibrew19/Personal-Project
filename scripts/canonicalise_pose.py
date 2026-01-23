import argparse
from pathlib import Path
import numpy as np


HIP_L = "LEFT_HIP"
HIP_R = "RIGHT_HIP"
SH_L = "LEFT_SHOULDER"
SH_R = "RIGHT_SHOULDER"


def canonicalise(npz_in: Path, npz_out: Path, use_world: bool = True):
    d = np.load(npz_in, allow_pickle=True)
    names = [str(n) for n in d["joint_names"]]

    def idx(name: str) -> int:
        if name not in names:
            raise ValueError(f"Missing joint {name}")
        return names.index(name)

    i_hl, i_hr = idx(HIP_L), idx(HIP_R)
    i_sl, i_sr = idx(SH_L), idx(SH_R)

    conf = d["conf"].astype(np.float32)

    if use_world and "world_xyz" in d.files:
        P = d["world_xyz"].astype(np.float32)   # (T,33,3)
        dim = 3
    else:
        P = d["xy"].astype(np.float32)          # (T,33,2)
        dim = 2

    # Pelvis centre
    pelvis = 0.5 * (P[:, i_hl, :dim] + P[:, i_hr, :dim])  # (T,dim)

    # Shoulder width (per frame)
    shoulder_vec = (P[:, i_sr, :dim] - P[:, i_sl, :dim])
    shoulder_w = np.linalg.norm(shoulder_vec, axis=1)

    # Use a robust constant scale (median over valid frames)
    valid = np.isfinite(shoulder_w) & (shoulder_w > 1e-6)
    if valid.any():
        scale = float(np.nanmedian(shoulder_w[valid]))
    else:
        scale = 1.0

    Pc = P[:, :, :dim] - pelvis[:, None, :]
    Pc = Pc / scale


    out = {k: d[k] for k in d.files}
    out["canon"] = Pc.astype(np.float32)   # (T,33,dim)
    out["canon_dim"] = np.array([dim], dtype=np.int32)
    out["canon_notes"] = np.array(["pelvis-centred, shoulder-width scaled"])
    npz_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_out, **out)
    print(f"Saved canonicalised pose: {npz_out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_npz", type=Path, required=True)
    p.add_argument("--out_npz", type=Path, required=True)
    p.add_argument("--use_world", action="store_true")
    args = p.parse_args()
    canonicalise(args.in_npz, args.out_npz, use_world=args.use_world)
