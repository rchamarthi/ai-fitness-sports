"""Extract 2D pose keypoints from video using MediaPipe Pose."""

import cv2
import mediapipe as mp
import numpy as np

from tennis_poc.config import MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE


def extract_poses(video_path: str) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Extract pose landmarks from every frame of a video.

    Args:
        video_path: Path to the input video file.

    Returns:
        landmarks: Array of shape (num_frames, 33, 4) with x, y, z, visibility
                   per landmark. x/y are in normalized [0,1] coords.
                   Frames where no pose is detected have all zeros.
        fps: Frames per second of the source video.
        frame_size: (width, height) of the source video.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps:.1f} fps, {total_frames} frames "
          f"({total_frames / fps:.1f}s)")

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,  # highest accuracy
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    all_landmarks = []
    frame_count = 0
    detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            frame_landmarks = np.array(
                [[lm.x, lm.y, lm.z, lm.visibility]
                 for lm in results.pose_landmarks.landmark],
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
    pose.close()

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
