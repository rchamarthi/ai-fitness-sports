"""Download a test video from YouTube for POC testing.

Usage:
    python -m tennis_poc.download_test_video URL [--output data/videos/test.mp4]

Recommended amateur tennis videos for testing (search on YouTube):
    - "Essential Tennis forehand lesson" — coach films student from side, clear form issues
    - "Intuitive Tennis beginner lesson" — amateur players with form corrections
    - "tennis forehand analysis 3.0 player" — NTRP 3.0 level players with obvious issues
    - "tennis practice rally side view" — raw practice footage
    - "r/10s forehand critique" — reddit tennis community form check videos

Look for: side view, stable camera, single player visible, 1-3 min, 720p+
"""

import argparse
import subprocess
import sys
from pathlib import Path


def download_video(url: str, output_path: str) -> None:
    """Download a YouTube video using yt-dlp."""
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]",
        "--merge-output-format", "mp4",
        "-o", output_path,
        url,
    ]

    print(f"Downloading: {url}")
    print(f"Output: {output_path}")
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print("Download failed. Make sure yt-dlp is installed: pip install yt-dlp")
        sys.exit(1)

    print(f"Downloaded to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Download a test video for POC")
    parser.add_argument("url", help="YouTube URL")
    parser.add_argument(
        "--output", "-o",
        default="tennis_poc/data/videos/test.mp4",
        help="Output file path",
    )
    args = parser.parse_args()
    download_video(args.url, args.output)


if __name__ == "__main__":
    main()
