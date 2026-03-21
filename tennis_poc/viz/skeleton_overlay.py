"""Draw pose skeleton overlay on video frames."""

import cv2
import numpy as np

from tennis_poc.config import SKELETON_CONNECTIONS


def render_skeleton_video(
    video_path: str,
    landmarks: np.ndarray,
    output_path: str,
    shot_labels: list[tuple[int, int, str]] | None = None,
) -> None:
    """Render video with skeleton overlay and optional shot labels.

    Args:
        video_path: Path to original video.
        landmarks: Array of shape (num_frames, 33, 4).
        output_path: Path for output MP4.
        shot_labels: Optional list of (start_frame, end_frame, label) tuples.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx < len(landmarks):
            frame_lm = landmarks[frame_idx]
            _draw_skeleton(frame, frame_lm, width, height)

            # Draw shot label if we're in a shot window
            if shot_labels:
                for start, end, label in shot_labels:
                    if start <= frame_idx <= end:
                        _draw_label(frame, label, width)
                        break

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Skeleton video saved to {output_path}")


def render_skeleton_frame(
    frame: np.ndarray,
    frame_landmarks: np.ndarray,
) -> np.ndarray:
    """Draw skeleton on a single frame. Returns a copy."""
    result = frame.copy()
    h, w = result.shape[:2]
    _draw_skeleton(result, frame_landmarks, w, h)
    return result


def _draw_skeleton(
    frame: np.ndarray,
    frame_lm: np.ndarray,
    width: int,
    height: int,
    confidence_threshold: float = 0.3,
) -> None:
    """Draw skeleton connections and joint dots on frame (in-place)."""
    # Draw connections
    for idx_a, idx_b in SKELETON_CONNECTIONS:
        if frame_lm[idx_a, 3] < confidence_threshold:
            continue
        if frame_lm[idx_b, 3] < confidence_threshold:
            continue

        pt_a = (int(frame_lm[idx_a, 0] * width), int(frame_lm[idx_a, 1] * height))
        pt_b = (int(frame_lm[idx_b, 0] * width), int(frame_lm[idx_b, 1] * height))

        # Color by average confidence: green = high, yellow = medium
        avg_conf = (frame_lm[idx_a, 3] + frame_lm[idx_b, 3]) / 2
        if avg_conf > 0.7:
            color = (0, 255, 0)  # green
        elif avg_conf > 0.5:
            color = (0, 255, 255)  # yellow
        else:
            color = (0, 100, 255)  # orange

        cv2.line(frame, pt_a, pt_b, color, 2, cv2.LINE_AA)

    # Draw joint dots
    for i in range(33):
        if frame_lm[i, 3] < confidence_threshold:
            continue
        pt = (int(frame_lm[i, 0] * width), int(frame_lm[i, 1] * height))
        cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 3, (0, 0, 255), -1, cv2.LINE_AA)


def _draw_label(frame: np.ndarray, label: str, width: int) -> None:
    """Draw shot type label at the top of the frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 3

    text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    x = (width - text_size[0]) // 2
    y = 50

    # Background rectangle
    cv2.rectangle(
        frame,
        (x - 10, y - text_size[1] - 10),
        (x + text_size[0] + 10, y + 10),
        (0, 0, 0),
        -1,
    )
    cv2.putText(frame, label, (x, y), font, font_scale, (255, 255, 255),
                thickness, cv2.LINE_AA)
