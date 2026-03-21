"""Step 1 test: Extract poses from a video and render skeleton overlay.

This is the first testable increment. Run it to verify:
1. MediaPipe detects the player correctly
2. Skeleton overlay tracks the body through swings
3. Detection rate is acceptable (aim for >90%)

Usage:
    python -m tennis_poc.test_pose_extraction --video tennis_poc/data/videos/test.mp4
"""

import argparse
from pathlib import Path

import numpy as np

from tennis_poc.core.pose_extractor import extract_poses, interpolate_missing
from tennis_poc.viz.skeleton_overlay import render_skeleton_video


def main():
    parser = argparse.ArgumentParser(description="Test pose extraction")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output-dir", default="tennis_poc/data/output",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract poses
    print("=" * 60)
    print("STEP 1: Extracting poses with MediaPipe")
    print("=" * 60)
    landmarks, fps, (width, height) = extract_poses(args.video)

    # Step 2: Interpolate missing frames
    print("\nInterpolating missing frames...")
    detected_before = np.sum(landmarks[:, 0, 3] > 0)
    landmarks = interpolate_missing(landmarks)
    detected_after = np.sum(landmarks[:, 0, 3] > 0)
    print(f"  Filled {detected_after - detected_before} frames via interpolation")

    # Step 3: Save raw landmarks for inspection
    landmarks_path = output_dir / "landmarks.npy"
    np.save(landmarks_path, landmarks)
    print(f"\nLandmarks saved to {landmarks_path}")
    print(f"  Shape: {landmarks.shape} (frames x 33 joints x 4 values)")

    # Step 4: Render skeleton overlay video
    print("\nRendering skeleton overlay video...")
    skeleton_path = output_dir / "skeleton_overlay.mp4"
    render_skeleton_video(args.video, landmarks, str(skeleton_path))

    # Step 5: Print summary stats
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total_frames = len(landmarks)
    detected = np.sum(landmarks[:, 0, 3] > 0)
    print(f"  Total frames: {total_frames}")
    print(f"  Poses detected: {detected} ({detected / total_frames * 100:.1f}%)")
    print(f"  Video duration: {total_frames / fps:.1f}s")
    print(f"  Output skeleton video: {skeleton_path}")
    print(f"  Output landmarks: {landmarks_path}")

    # Step 6: Quick wrist velocity preview (teaser for shot detection)
    print("\n--- Wrist velocity preview (for shot detection tuning) ---")
    right_wrist = landmarks[:, 16, :2]  # x, y
    velocity = np.linalg.norm(np.diff(right_wrist, axis=0), axis=1) * fps
    print(f"  Mean wrist velocity: {velocity.mean():.3f}")
    print(f"  Max wrist velocity:  {velocity.max():.3f}")
    print(f"  Std wrist velocity:  {velocity.std():.3f}")
    print(f"  Suggested shot detection threshold: {velocity.max() * 0.25:.3f}")


if __name__ == "__main__":
    main()
