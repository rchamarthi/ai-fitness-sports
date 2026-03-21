"""Central configuration for the tennis POC pipeline."""

# MediaPipe Pose landmark indices (33 total)
# See: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
LANDMARKS = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# Key landmarks for tennis analysis
TENNIS_LANDMARKS = {
    "shoulders": (LANDMARKS["left_shoulder"], LANDMARKS["right_shoulder"]),
    "elbows": (LANDMARKS["left_elbow"], LANDMARKS["right_elbow"]),
    "wrists": (LANDMARKS["left_wrist"], LANDMARKS["right_wrist"]),
    "hips": (LANDMARKS["left_hip"], LANDMARKS["right_hip"]),
    "knees": (LANDMARKS["left_knee"], LANDMARKS["right_knee"]),
    "ankles": (LANDMARKS["left_ankle"], LANDMARKS["right_ankle"]),
}

# Video processing
TARGET_FPS = 30  # Process at this FPS (skip frames if source is higher)
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Shot detection parameters (will be calibrated on test video)
SHOT_DETECTION = {
    "velocity_threshold_factor": 0.25,  # fraction of max velocity
    "min_peak_distance_sec": 1.5,       # minimum seconds between shots
    "min_shot_duration_sec": 0.3,       # ignore shots shorter than this
    "max_shot_duration_sec": 3.0,       # ignore shots longer than this
    "smoothing_sigma": 3,               # Gaussian smoothing sigma in frames
    "pre_peak_window_sec": 0.8,         # how far before peak to look for shot start
    "post_peak_window_sec": 0.6,        # how far after peak to look for shot end
}

# Skeleton drawing
SKELETON_CONNECTIONS = [
    # Torso
    (LANDMARKS["left_shoulder"], LANDMARKS["right_shoulder"]),
    (LANDMARKS["left_shoulder"], LANDMARKS["left_hip"]),
    (LANDMARKS["right_shoulder"], LANDMARKS["right_hip"]),
    (LANDMARKS["left_hip"], LANDMARKS["right_hip"]),
    # Left arm
    (LANDMARKS["left_shoulder"], LANDMARKS["left_elbow"]),
    (LANDMARKS["left_elbow"], LANDMARKS["left_wrist"]),
    # Right arm
    (LANDMARKS["right_shoulder"], LANDMARKS["right_elbow"]),
    (LANDMARKS["right_elbow"], LANDMARKS["right_wrist"]),
    # Left leg
    (LANDMARKS["left_hip"], LANDMARKS["left_knee"]),
    (LANDMARKS["left_knee"], LANDMARKS["left_ankle"]),
    # Right leg
    (LANDMARKS["right_hip"], LANDMARKS["right_knee"]),
    (LANDMARKS["right_knee"], LANDMARKS["right_ankle"]),
]
