"""Plot joint angle time series with reference bands for each shot."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tennis_poc.core.joint_angles import angle_between_points_series
from tennis_poc.core.reference_db import JOINT_DEFINITIONS, GENERIC_TO_SIDED, get_reference
from tennis_poc.core.phase_segmenter import segment_phases


def plot_joint_angles(landmarks, shot, shot_type, fps, output_path, dominant_hand="right"):
    """Plot angle time series with reference bands for each joint during a shot.

    Creates a 2x2 grid of plots showing elbow, shoulder, knee, and hip angles
    over time, with shaded reference bands and phase boundaries.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shot: A Shot dataclass instance.
        shot_type: "forehand", "backhand", or "serve".
        fps: Frames per second.
        output_path: Path to save the plot image.
        dominant_hand: "right" or "left".
    """
    phases = segment_phases(landmarks, shot, fps, dominant_hand)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    joints = ["elbow_angle", "shoulder_angle", "knee_angle", "hip_angle"]

    hand_idx = 0 if dominant_hand == "right" else 1

    for ax, joint in zip(axes.flat, joints):
        sided = GENERIC_TO_SIDED[joint][hand_idx]
        a_idx, b_idx, c_idx = JOINT_DEFINITIONS[sided]

        start = shot.start_frame
        end = shot.end_frame + 1
        end = min(end, landmarks.shape[0])

        a = landmarks[start:end, a_idx, :3]
        b = landmarks[start:end, b_idx, :3]
        c = landmarks[start:end, c_idx, :3]

        angles = angle_between_points_series(a, b, c)
        time = np.arange(len(angles)) / fps

        # Plot angle curve
        ax.plot(time, angles, color="#2196F3", linewidth=1.5)

        # Mark phase boundaries
        phase_map = {
            "preparation": (phases.preparation, "#4CAF50", 0.1),
            "contact": (phases.contact, "#FF9800", 0.15),
            "follow_through": (phases.follow_through, "#F44336", 0.1),
        }

        for phase_name, (phase_range, color, alpha) in phase_map.items():
            t_start = (phase_range.start_frame - start) / fps
            t_end = (phase_range.end_frame - start) / fps
            ax.axvspan(t_start, t_end, alpha=alpha, color=color, label=phase_name)

            # Draw reference band for this phase
            ref = get_reference(shot_type, phase_name, joint)
            if ref is not None:
                ax.fill_between(
                    [t_start, t_end],
                    ref[0], ref[1],
                    alpha=0.15, color=color, linestyle="--",
                )

        # Mark contact point
        contact_t = (shot.peak_frame - start) / fps
        ax.axvline(contact_t, color="#FF9800", linestyle="--", alpha=0.7, linewidth=1)

        ax.set_title(joint.replace("_", " ").title())
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Angle (degrees)")
        ax.set_ylim(0, 200)
        ax.grid(True, alpha=0.3)

    # Add legend to first axis
    axes[0, 0].legend(fontsize=7, loc="upper right")

    fig.suptitle(f"{shot_type.title()} - Joint Angles", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()
