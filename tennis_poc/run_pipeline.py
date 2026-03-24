"""End-to-end tennis analysis pipeline.

Usage:
    python -m tennis_poc.run_pipeline --video <path> [--hand right] [--output-dir output/]

This orchestrates all L0-L3 components:
  1. Extract poses from video
  2. Interpolate missing frames
  3. Detect shots
  4. Classify shots (forehand/backhand) and detect serves
  5. Score form against reference angles
  6. Generate per-shot reports
  7. Generate visualizations (timeline, angle plots)
  8. Save analysis JSON with all results
"""

import argparse
import json
import os
import sys

import numpy as np


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from tennis_poc.core.pose_extractor import extract_poses, interpolate_missing
from tennis_poc.core.shot_detector import detect_shots, get_wrist_velocity
from tennis_poc.core.shot_classifier import classify_shots
from tennis_poc.core.serve_detector import detect_serves
from tennis_poc.core.form_scorer import score_shots
from tennis_poc.core.report_generator import (
    generate_session_report,
    report_to_dict,
    report_to_summary,
    session_report_to_dict,
)
from tennis_poc.viz.shot_timeline import plot_shot_timeline
from tennis_poc.viz.angle_plots import plot_joint_angles


def run_pipeline(video_path, dominant_hand="right", output_dir="output"):
    """Run the full tennis analysis pipeline.

    Args:
        video_path: Path to the input video file.
        dominant_hand: "right" or "left".
        output_dir: Directory to save all output files.

    Returns:
        dict with the full analysis results.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Extract poses
    print("=" * 60)
    print("Step 1: Extracting poses...")
    print("=" * 60)
    landmarks, fps, frame_size = extract_poses(video_path)

    # Step 2: Interpolate missing frames
    print("\nStep 2: Interpolating missing frames...")
    landmarks = interpolate_missing(landmarks)

    # Step 3: Detect shots
    print("\nStep 3: Detecting shots...")
    shots = detect_shots(landmarks, fps, dominant_hand)

    if len(shots) == 0:
        print("\nNo shots detected. Saving minimal analysis.")
        analysis = {
            "video_path": video_path,
            "dominant_hand": dominant_hand,
            "fps": fps,
            "frame_size": list(frame_size),
            "num_frames": landmarks.shape[0],
            "num_shots": 0,
            "shots": [],
            "session_summary": {
                "num_shots": 0,
                "average_score": 0.0,
                "shot_type_counts": {},
            },
        }
        analysis_path = os.path.join(output_dir, "analysis.json")
        with open(analysis_path, "w") as f:
            json.dump(analysis, f, indent=2, cls=_NumpyEncoder)
        print(f"Analysis saved to {analysis_path}")
        return analysis

    # Step 4: Classify shots
    print(f"\nStep 4: Classifying {len(shots)} shots...")
    shot_types = classify_shots(landmarks, shots, dominant_hand)
    serve_flags = detect_serves(landmarks, shots, dominant_hand)

    # Override type to "serve" if serve detected
    for i, is_srv in enumerate(serve_flags):
        if is_srv:
            shot_types[i] = "serve"

    type_summary = {}
    for st in shot_types:
        type_summary[st] = type_summary.get(st, 0) + 1
    print(f"  Shot types: {type_summary}")

    # Step 5: Score form
    print("\nStep 5: Scoring form...")
    scores = score_shots(landmarks, shots, shot_types, fps, dominant_hand)
    for i, sc in enumerate(scores):
        print(f"  Shot {i + 1} ({shot_types[i]}): {sc.overall_score:.1f}/100")

    # Step 6: Generate reports
    print("\nStep 6: Generating reports...")
    session_report = generate_session_report(
        landmarks, shots, shot_types, fps, dominant_hand
    )

    for report in session_report.shot_reports:
        summary = report_to_summary(report)
        print(f"\n{summary}")

    # Step 7: Generate visualizations
    print("\nStep 7: Generating visualizations...")

    # Shot timeline
    wrist_velocity = get_wrist_velocity(landmarks, fps, dominant_hand)
    timeline_path = os.path.join(output_dir, "shot_timeline.png")
    plot_shot_timeline(shots, wrist_velocity, fps, timeline_path, shot_types)

    # Per-shot angle plots
    for i, (shot, stype) in enumerate(zip(shots, shot_types)):
        angle_path = os.path.join(output_dir, f"shot_{i + 1}_angles.png")
        plot_joint_angles(landmarks, shot, stype, fps, angle_path, dominant_hand)
        print(f"  Angle plot for shot {i + 1} saved to {angle_path}")

    # Step 8: Save analysis JSON
    print("\nStep 8: Saving analysis JSON...")
    session_dict = session_report_to_dict(session_report)

    analysis = {
        "video_path": video_path,
        "dominant_hand": dominant_hand,
        "fps": fps,
        "frame_size": list(frame_size),
        "num_frames": int(landmarks.shape[0]),
        "num_shots": len(shots),
        "shots": [
            {
                "index": i,
                "type": shot_types[i],
                "start_frame": shots[i].start_frame,
                "end_frame": shots[i].end_frame,
                "peak_frame": shots[i].peak_frame,
                "peak_velocity": float(shots[i].peak_velocity),
                "confidence": float(shots[i].confidence),
                "is_serve": serve_flags[i],
                "score": report_to_dict(session_report.shot_reports[i]),
            }
            for i in range(len(shots))
        ],
        "session_summary": {
            "num_shots": session_dict["num_shots"],
            "average_score": session_dict["average_score"],
            "shot_type_counts": session_dict["shot_type_counts"],
            "timestamp": session_dict["timestamp"],
        },
    }

    analysis_path = os.path.join(output_dir, "analysis.json")
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2, cls=_NumpyEncoder)
    print(f"\nAnalysis saved to {analysis_path}")

    # Print session summary
    print("\n" + "=" * 60)
    print("SESSION SUMMARY")
    print("=" * 60)
    print(f"Total shots: {len(shots)}")
    print(f"Shot types: {type_summary}")
    print(f"Average form score: {session_report.average_score:.1f}/100")
    print(f"Output directory: {output_dir}")
    print("=" * 60)

    return analysis


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end tennis analysis pipeline",
    )
    parser.add_argument(
        "--video", required=True, help="Path to the input video file"
    )
    parser.add_argument(
        "--hand", default="right", choices=["right", "left"],
        help="Dominant hand (default: right)",
    )
    parser.add_argument(
        "--output-dir", default="output",
        help="Directory to save output files (default: output/)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(args.video, args.hand, args.output_dir)


if __name__ == "__main__":
    main()
