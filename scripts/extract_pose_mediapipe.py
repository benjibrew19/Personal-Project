import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def extract_pose_tasks(video_path: Path, model_path: Path, out_path: Path, max_frames: int | None = None) -> None:
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError("Could not read FPS from video.")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        frame_count = min(frame_count, max_frames)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        # You can tweak these later; keep simple for now.
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    # Storage
    ts = np.zeros((frame_count,), dtype=np.float32)
    xy = np.full((frame_count, 33, 2), np.nan, dtype=np.float32)       # image coords in pixels
    conf = np.zeros((frame_count, 33), dtype=np.float32)              # per-landmark "presence" when available
    world_xyz = np.full((frame_count, 33, 3), np.nan, dtype=np.float32)  # world coords (metres-ish), model-defined

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for idx in tqdm(range(frame_count), desc=f"PoseTasks: {video_path.name}"):
            ok, bgr = cap.read()
            if not ok:
                ts = ts[:idx]
                xy = xy[:idx]
                conf = conf[:idx]
                world_xyz = world_xyz[:idx]
                break

            t_sec = idx / fps
            ts[idx] = t_sec

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO mode requires a timestamp in milliseconds that increases monotonically
            timestamp_ms = int(round(t_sec * 1000.0))
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if not result.pose_landmarks:
                continue

            # Use the first detected pose
            lm2d = result.pose_landmarks[0]
            for j, lm in enumerate(lm2d):
                xy[idx, j, 0] = lm.x * w
                xy[idx, j, 1] = lm.y * h
                # In Tasks API, landmarks include 'presence' (and sometimes 'visibility' depending on model)
                if hasattr(lm, "presence") and lm.presence is not None:
                    conf[idx, j] = float(lm.presence)
                elif hasattr(lm, "visibility") and lm.visibility is not None:
                    conf[idx, j] = float(lm.visibility)

            if result.pose_world_landmarks:
                lm3d = result.pose_world_landmarks[0]
                for j, lm in enumerate(lm3d):
                    world_xyz[idx, j, 0] = lm.x
                    world_xyz[idx, j, 1] = lm.y
                    world_xyz[idx, j, 2] = lm.z

    cap.release()

    joint_names = [lm.name for lm in mp.solutions.pose.PoseLandmark] if hasattr(mp, "solutions") else [
        # Fallback names (33) if solutions is absent; keep indices stable.
        "NOSE","LEFT_EYE_INNER","LEFT_EYE","LEFT_EYE_OUTER","RIGHT_EYE_INNER","RIGHT_EYE","RIGHT_EYE_OUTER",
        "LEFT_EAR","RIGHT_EAR","MOUTH_LEFT","MOUTH_RIGHT","LEFT_SHOULDER","RIGHT_SHOULDER","LEFT_ELBOW","RIGHT_ELBOW",
        "LEFT_WRIST","RIGHT_WRIST","LEFT_PINKY","RIGHT_PINKY","LEFT_INDEX","RIGHT_INDEX","LEFT_THUMB","RIGHT_THUMB",
        "LEFT_HIP","RIGHT_HIP","LEFT_KNEE","RIGHT_KNEE","LEFT_ANKLE","RIGHT_ANKLE","LEFT_HEEL","RIGHT_HEEL",
        "LEFT_FOOT_INDEX","RIGHT_FOOT_INDEX"
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        t=ts,
        xy=xy,
        conf=conf,
        world_xyz=world_xyz,
        joint_names=np.array(joint_names),
        fps=np.array([fps], dtype=np.float32),
        width=np.array([w], dtype=np.int32),
        height=np.array([h], dtype=np.int32),
        video=str(video_path),
        model=str(model_path),
    )
    print(f"Saved pose to: {out_path} (T={xy.shape[0]} frames)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max_frames", type=int, default=None)
    args = p.parse_args()
    extract_pose_tasks(args.video, args.model, args.out, args.max_frames)
