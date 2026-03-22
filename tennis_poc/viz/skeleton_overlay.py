"""Draw pose skeleton overlay on video frames with debug info panel."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from tennis_poc.config import SKELETON_CONNECTIONS, LANDMARKS


@dataclass
class FrameDebugInfo:
    """All inferred data for a single frame, displayed in the debug panel."""
    # Scene context
    scene_type: str = ""          # "wall practice", "singles rally", "doubles", "serving practice"
    player_count: int = 0         # how many players detected/visible
    player_position: str = ""     # "baseline", "net", "service line", "mid-court"

    # Shot state
    shot_state: str = ""          # "idle", "preparing", "swinging", "follow-through"
    shot_number: int = 0          # current shot index in session
    shot_type: str = ""           # "forehand", "backhand", "serve", "volley", "overhead"
    shot_direction: str = ""      # "cross-court", "down the line", "inside-out", "lob"
    shot_quality: str = ""        # "good", "great technique", "needs work"

    # Pose data
    pose_confidence: float = 0.0  # overall pose detection confidence
    wrist_velocity: float = 0.0   # current wrist speed
    elbow_angle: float = 0.0      # degrees
    knee_bend: float = 0.0        # degrees
    hip_rotation: float = 0.0     # degrees
    shoulder_turn: float = 0.0    # degrees

    # Form feedback (shown during/after shot)
    form_score: int = 0           # 0-100
    feedback_lines: list[str] = field(default_factory=list)  # e.g., ["bend your knees more", "good follow-through"]

    # Timing
    timestamp: float = 0.0        # seconds into video
    frame_number: int = 0


def render_debug_video(
    video_path: str,
    landmarks: np.ndarray,
    output_path: str,
    debug_info: list[FrameDebugInfo] | None = None,
    shots: list | None = None,
) -> None:
    """Render video with skeleton overlay and debug info panel.

    Args:
        video_path: Path to original video.
        landmarks: Array of shape (num_frames, 33, 4).
        output_path: Path for output MP4.
        debug_info: Per-frame debug info. If None, generates basic info from landmarks.
        shots: Optional list of Shot objects for shot state display.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Panel goes on top — calculate panel height
    panel_height = 180
    out_width = max(width, 640)  # ensure panel has enough room for text
    out_height = height + panel_height

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))

    # If no debug info provided, generate basic info from landmarks
    if debug_info is None:
        debug_info = _generate_basic_debug_info(landmarks, fps, shots)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame if needed to match output width
        if width != out_width:
            frame = cv2.resize(frame, (out_width, height))

        # Draw skeleton on video frame
        if frame_idx < len(landmarks):
            _draw_skeleton(frame, landmarks[frame_idx], out_width, height)

        # Create debug panel
        panel = np.zeros((panel_height, out_width, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)  # dark gray background

        if frame_idx < len(debug_info):
            _draw_debug_panel(panel, debug_info[frame_idx], out_width, panel_height)

        # Stack panel on top of frame
        combined = np.vstack([panel, frame])
        out.write(combined)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Debug video saved to {output_path} ({frame_idx} frames, {out_width}x{out_height})")


def _generate_basic_debug_info(
    landmarks: np.ndarray,
    fps: float,
    shots: list | None = None,
) -> list[FrameDebugInfo]:
    """Generate basic debug info from landmarks and shot data."""
    from tennis_poc.core.joint_angles import (
        angle_between_points,
        velocity,
    )

    num_frames = len(landmarks)
    info_list = []

    # Pre-compute wrist velocity
    right_wrist = landmarks[:, LANDMARKS["right_wrist"], :2]
    wrist_vel = velocity(right_wrist, fps, sigma=3.0)

    # Build shot lookup: frame -> (shot_index, phase)
    shot_lookup = {}
    if shots:
        for i, shot in enumerate(shots):
            peak = shot.peak_frame
            for f in range(shot.start_frame, shot.end_frame + 1):
                if f < peak - int(fps * 0.1):
                    phase = "preparing"
                elif f <= peak + int(fps * 0.1):
                    phase = "swinging"
                else:
                    phase = "follow-through"
                shot_lookup[f] = (i, phase)

    for f in range(num_frames):
        info = FrameDebugInfo()
        info.frame_number = f
        info.timestamp = f / fps

        lm = landmarks[f]

        # Pose confidence (average visibility of key joints)
        key_joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26]  # shoulders, elbows, wrists, hips, knees
        vis = [lm[j, 3] for j in key_joints if lm[j, 3] > 0]
        info.pose_confidence = float(np.mean(vis)) if vis else 0.0

        # Player count (basic: 1 if pose detected)
        info.player_count = 1 if info.pose_confidence > 0.3 else 0

        # Wrist velocity
        info.wrist_velocity = float(wrist_vel[f])

        # Key angles (if pose is good)
        if info.pose_confidence > 0.3:
            # Elbow angle: shoulder-elbow-wrist
            info.elbow_angle = angle_between_points(
                lm[LANDMARKS["right_shoulder"], :2],
                lm[LANDMARKS["right_elbow"], :2],
                lm[LANDMARKS["right_wrist"], :2],
            )
            # Knee bend: hip-knee-ankle
            info.knee_bend = angle_between_points(
                lm[LANDMARKS["right_hip"], :2],
                lm[LANDMARKS["right_knee"], :2],
                lm[LANDMARKS["right_ankle"], :2],
            )
            # Hip rotation (approximated by hip-to-hip width ratio)
            hip_width = abs(lm[LANDMARKS["left_hip"], 0] - lm[LANDMARKS["right_hip"], 0])
            shoulder_width = abs(lm[LANDMARKS["left_shoulder"], 0] - lm[LANDMARKS["right_shoulder"], 0])
            if shoulder_width > 0.01:
                rotation_ratio = hip_width / shoulder_width
                info.hip_rotation = float(np.degrees(np.arccos(np.clip(rotation_ratio, 0, 1))))
            # Shoulder turn (similar)
            info.shoulder_turn = info.hip_rotation * 0.8  # rough approximation

        # Shot state
        if f in shot_lookup:
            shot_idx, phase = shot_lookup[f]
            info.shot_state = phase
            info.shot_number = shot_idx + 1
            # Shot type will be filled by classifier (for now show "detecting...")
            info.shot_type = getattr(shots[shot_idx], 'shot_type', '') if shots else ''
        else:
            info.shot_state = "idle"

        # Scene type (basic heuristic — can be improved)
        info.scene_type = "practice"

        info_list.append(info)

    return info_list


def _draw_debug_panel(
    panel: np.ndarray,
    info: FrameDebugInfo,
    width: int,
    panel_height: int,
) -> None:
    """Draw the debug info panel with all inferred data."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_small = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)
    gray = (160, 160, 160)
    green = (0, 220, 0)
    yellow = (0, 220, 220)
    orange = (0, 140, 255)
    red = (0, 0, 255)
    cyan = (220, 220, 0)

    y = 20  # starting y position
    col1 = 10      # left column
    col2 = width // 3        # middle column
    col3 = (width * 2) // 3  # right column

    # === Row 1: Scene + Time + Shot State ===
    # Timestamp
    minutes = int(info.timestamp) // 60
    seconds = info.timestamp % 60
    time_str = f"{minutes}:{seconds:05.2f}  |  Frame {info.frame_number}"
    cv2.putText(panel, time_str, (col1, y), font, 0.45, gray, 1, cv2.LINE_AA)

    # Scene type
    scene_str = f"Scene: {info.scene_type}" if info.scene_type else "Scene: --"
    cv2.putText(panel, scene_str, (col2, y), font, 0.45, white, 1, cv2.LINE_AA)

    # Pose confidence
    conf_color = green if info.pose_confidence > 0.7 else (yellow if info.pose_confidence > 0.4 else red)
    conf_str = f"Pose: {info.pose_confidence:.0%}"
    cv2.putText(panel, conf_str, (col3, y), font, 0.45, conf_color, 1, cv2.LINE_AA)

    # Divider line
    y += 10
    cv2.line(panel, (col1, y), (width - 10, y), (80, 80, 80), 1)

    # === Row 2: Shot Detection ===
    y += 22

    # Shot state with color coding
    state_colors = {
        "idle": gray,
        "preparing": yellow,
        "swinging": orange,
        "follow-through": cyan,
    }
    state_color = state_colors.get(info.shot_state, gray)

    if info.shot_state == "idle":
        shot_str = "No active shot  |  Waiting for swing..."
        cv2.putText(panel, shot_str, (col1, y), font, 0.5, gray, 1, cv2.LINE_AA)
    else:
        # Shot number + state
        shot_str = f"SHOT #{info.shot_number}"
        cv2.putText(panel, shot_str, (col1, y), font, 0.6, state_color, 2, cv2.LINE_AA)

        state_str = f"[{info.shot_state.upper()}]"
        cv2.putText(panel, state_str, (col1 + 130, y), font, 0.5, state_color, 1, cv2.LINE_AA)

        # Shot type + direction
        type_str = info.shot_type if info.shot_type else "classifying..."
        if info.shot_direction:
            type_str += f" | {info.shot_direction}"
        cv2.putText(panel, type_str, (col2, y), font, 0.5, white, 1, cv2.LINE_AA)

        # Shot quality
        if info.shot_quality:
            cv2.putText(panel, info.shot_quality, (col3, y), font, 0.5, green, 1, cv2.LINE_AA)

    # === Row 3: Key Metrics ===
    y += 28

    # Wrist velocity with bar
    vel_str = f"Wrist vel: {info.wrist_velocity:.2f}"
    cv2.putText(panel, vel_str, (col1, y), font_small, 0.42, gray, 1, cv2.LINE_AA)
    bar_x = col1 + 140
    bar_width = min(int(info.wrist_velocity * 150), 200)
    bar_color = green if info.wrist_velocity < 0.5 else (yellow if info.wrist_velocity < 1.0 else orange)
    cv2.rectangle(panel, (bar_x, y - 10), (bar_x + bar_width, y), bar_color, -1)

    # Elbow angle
    elbow_str = f"Elbow: {info.elbow_angle:.0f} deg"
    cv2.putText(panel, elbow_str, (col2, y), font_small, 0.42, white, 1, cv2.LINE_AA)

    # Knee bend
    knee_str = f"Knee: {info.knee_bend:.0f} deg"
    cv2.putText(panel, knee_str, (col3, y), font_small, 0.42, white, 1, cv2.LINE_AA)

    # === Row 4: More angles ===
    y += 22
    hip_str = f"Hip rotation: {info.hip_rotation:.0f} deg"
    cv2.putText(panel, hip_str, (col1, y), font_small, 0.42, white, 1, cv2.LINE_AA)

    shoulder_str = f"Shoulder turn: {info.shoulder_turn:.0f} deg"
    cv2.putText(panel, shoulder_str, (col2, y), font_small, 0.42, white, 1, cv2.LINE_AA)

    # Form score (if during/after shot)
    if info.form_score > 0:
        score_color = green if info.form_score >= 70 else (yellow if info.form_score >= 40 else red)
        score_str = f"Form: {info.form_score}/100"
        cv2.putText(panel, score_str, (col3, y), font, 0.55, score_color, 2, cv2.LINE_AA)

    # === Row 5: Feedback lines ===
    y += 10
    cv2.line(panel, (col1, y), (width - 10, y), (80, 80, 80), 1)
    y += 18

    if info.feedback_lines:
        for line in info.feedback_lines[:2]:  # max 2 lines
            cv2.putText(panel, line, (col1, y), font_small, 0.45, cyan, 1, cv2.LINE_AA)
            y += 18
    else:
        cv2.putText(panel, "Feedback: --", (col1, y), font_small, 0.42, gray, 1, cv2.LINE_AA)


# === Original simple overlay (kept for backward compatibility) ===

def render_skeleton_video(
    video_path: str,
    landmarks: np.ndarray,
    output_path: str,
    shot_labels: list[tuple[int, int, str]] | None = None,
) -> None:
    """Render video with skeleton overlay and optional shot labels (simple version)."""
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


def _draw_skeleton(
    frame: np.ndarray,
    frame_lm: np.ndarray,
    width: int,
    height: int,
    confidence_threshold: float = 0.3,
) -> None:
    """Draw skeleton connections and joint dots on frame (in-place)."""
    for idx_a, idx_b in SKELETON_CONNECTIONS:
        if frame_lm[idx_a, 3] < confidence_threshold:
            continue
        if frame_lm[idx_b, 3] < confidence_threshold:
            continue

        pt_a = (int(frame_lm[idx_a, 0] * width), int(frame_lm[idx_a, 1] * height))
        pt_b = (int(frame_lm[idx_b, 0] * width), int(frame_lm[idx_b, 1] * height))

        avg_conf = (frame_lm[idx_a, 3] + frame_lm[idx_b, 3]) / 2
        if avg_conf > 0.7:
            color = (0, 255, 0)
        elif avg_conf > 0.5:
            color = (0, 255, 255)
        else:
            color = (0, 100, 255)

        cv2.line(frame, pt_a, pt_b, color, 2, cv2.LINE_AA)

    for i in range(33):
        if frame_lm[i, 3] < confidence_threshold:
            continue
        pt = (int(frame_lm[i, 0] * width), int(frame_lm[i, 1] * height))
        cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 3, (0, 0, 255), -1, cv2.LINE_AA)


def _draw_label(frame: np.ndarray, label: str, width: int) -> None:
    """Draw shot type label at the top of the frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(label, font, 1.2, 3)[0]
    x = (width - text_size[0]) // 2
    y = 50
    cv2.rectangle(frame, (x - 10, y - text_size[1] - 10), (x + text_size[0] + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(frame, label, (x, y), font, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
