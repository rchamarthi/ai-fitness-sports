"""Extract 2D pose keypoints from video using MediaPipe Pose Landmarker (Tasks API)."""

import os

import cv2
import mediapipe as mp
import numpy as np

from tennis_poc.config import MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE

# Default model path relative to project root
_DEFAULT_MODEL = os.path.join(
    os.path.dirname(__file__), "..", "data", "pose_landmarker_heavy.task"
)


def extract_poses(
    video_path: str,
    model_path: str | None = None,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Extract pose landmarks from every frame of a video.

    Args:
        video_path: Path to the input video file.
        model_path: Path to the MediaPipe pose landmarker .task model file.

    Returns:
        landmarks: Array of shape (num_frames, 33, 4) with x, y, z, visibility
                   per landmark. x/y are in normalized [0,1] coords.
                   Frames where no pose is detected have all zeros.
        fps: Frames per second of the source video.
        frame_size: (width, height) of the source video.
    """
    if model_path is None:
        model_path = os.path.abspath(_DEFAULT_MODEL)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Pose model not found at {model_path}. "
            "Download it with: curl -L -o tennis_poc/data/pose_landmarker_heavy.task "
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps:.1f} fps, {total_frames} frames "
          f"({total_frames / fps:.1f}s)")

    # Set up PoseLandmarker with the Tasks API
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        min_pose_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        num_poses=1,  # single player
    )

    landmarker = PoseLandmarker.create_from_options(options)

    all_landmarks = []
    frame_count = 0
    detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # MediaPipe Tasks API expects RGB mp.Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamp in milliseconds
        timestamp_ms = int(frame_count * 1000 / fps)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            # First detected pose
            pose_lms = results.pose_landmarks[0]
            frame_landmarks = np.array(
                [[lm.x, lm.y, lm.z, lm.visibility]
                 for lm in pose_lms],
                dtype=np.float32,
            )
            detected_count += 1
        else:
            frame_landmarks = np.zeros((33, 4), dtype=np.float32)

        all_landmarks.append(frame_landmarks)
        frame_count += 1

        if frame_count % 100 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames "
                  f"({detected_count} poses detected)")

    cap.release()
    landmarker.close()

    landmarks = np.array(all_landmarks, dtype=np.float32)
    detection_rate = detected_count / max(frame_count, 1) * 100
    print(f"Done: {frame_count} frames, {detected_count} poses "
          f"({detection_rate:.1f}% detection rate)")

    return landmarks, fps, (width, height)


def interpolate_missing(landmarks: np.ndarray) -> np.ndarray:
    """Fill in frames where pose detection failed via linear interpolation.

    Only interpolates gaps of up to 5 frames. Larger gaps are left as zeros.
    """
    result = landmarks.copy()
    max_gap = 5

    for joint in range(33):
        for coord in range(4):
            signal = result[:, joint, coord]
            # Find valid (non-zero) frames — use visibility (coord 3) as mask
            valid = result[:, joint, 3] > 0

            if coord == 3:
                # For visibility itself, just check if non-zero
                valid = signal > 0

            if valid.sum() < 2:
                continue

            # Find gaps
            invalid_indices = np.where(~valid)[0]
            if len(invalid_indices) == 0:
                continue

            # Group consecutive invalid indices
            gaps = np.split(invalid_indices,
                            np.where(np.diff(invalid_indices) != 1)[0] + 1)

            for gap in gaps:
                if len(gap) > max_gap:
                    continue
                start = gap[0] - 1
                end = gap[-1] + 1
                if start < 0 or end >= len(signal):
                    continue
                if not valid[start] or not valid[end]:
                    continue
                # Linear interpolation
                frac = np.linspace(0, 1, len(gap) + 2)[1:-1]
                signal[gap] = signal[start] + frac * (signal[end] - signal[start])

    return result
