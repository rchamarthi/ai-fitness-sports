"""Step 2 test: Detect shots and render debug overlay video.

Requires: landmarks.npy from test_pose_extraction.py + original video

Usage:
    python -m tennis_poc.test_shot_detection --video tennis_poc/data/videos/wall_practice.mp4 --landmarks tennis_poc/data/output/wall_practice/landmarks.npy
"""

import argparse
from pathlib import Path

import numpy as np

from tennis_poc.core.shot_detector import detect_shots, get_wrist_velocity
from tennis_poc.viz.shot_timeline import plot_shot_timeline
from tennis_poc.viz.skeleton_overlay import render_debug_video


def main():
    parser = argparse.ArgumentParser(description="Test shot detection")
    parser.add_argument("--video", default=None,
                        help="Path to original video (for debug overlay)")
    parser.add_argument("--landmarks", default="tennis_poc/data/output/landmarks.npy",
                        help="Path to landmarks.npy from pose extraction")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Video FPS")
    parser.add_argument("--hand", default="right", choices=["right", "left"],
                        help="Dominant hand")
    parser.add_argument("--output-dir", default="tennis_poc/data/output",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load landmarks
    print("Loading landmarks...")
    landmarks = np.load(args.landmarks)
    print(f"  Shape: {landmarks.shape} ({landmarks.shape[0]} frames)")

    # Detect shots
    print("\n" + "=" * 60)
    print("SHOT DETECTION")
    print("=" * 60)
    shots = detect_shots(landmarks, args.fps, dominant_hand=args.hand)

    # Print results
    print(f"\n{'#':<4} {'Start':>8} {'Peak':>8} {'End':>8} {'Duration':>10} {'Velocity':>10} {'Conf':>6}")
    print("-" * 60)
    for i, shot in enumerate(shots):
        t_start = shot.start_frame / args.fps
        t_peak = shot.peak_frame / args.fps
        t_end = shot.end_frame / args.fps
        duration = t_end - t_start
        print(f"{i + 1:<4} {t_start:>7.2f}s {t_peak:>7.2f}s {t_end:>7.2f}s "
              f"{duration:>9.2f}s {shot.peak_velocity:>9.3f} {shot.confidence:>5.2f}")

    # Get velocity signal and plot timeline
    wrist_vel = get_wrist_velocity(landmarks, args.fps, dominant_hand=args.hand)
    timeline_path = output_dir / "shot_timeline.png"
    plot_shot_timeline(shots, wrist_vel, args.fps, str(timeline_path))

    # Render debug overlay video if video path provided
    if args.video:
        print("\nRendering debug overlay video...")
        debug_path = output_dir / "debug_overlay.mp4"
        render_debug_video(
            args.video, landmarks, str(debug_path), shots=shots,
        )

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total shots detected: {len(shots)}")
    if shots:
        durations = [(s.end_frame - s.start_frame) / args.fps for s in shots]
        print(f"  Avg shot duration: {np.mean(durations):.2f}s")
        print(f"  Avg peak velocity: {np.mean([s.peak_velocity for s in shots]):.3f}")
        print(f"  Avg confidence: {np.mean([s.confidence for s in shots]):.2f}")
    print(f"  Timeline plot: {timeline_path}")
    if args.video:
        print(f"  Debug video: {output_dir / 'debug_overlay.mp4'}")


if __name__ == "__main__":
    main()
