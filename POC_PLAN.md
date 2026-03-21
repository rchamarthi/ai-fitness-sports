# Tennis POC Plan -- AI Sports Coaching

## Overview

This POC validates the full loop of video input → action segmentation → form analysis → real-time feedback, focused on tennis as the first sport. Each stage builds on the previous.

---

## Stage 1 -- Offline Video Segmentation + Shot Analysis

- **Goal**: Take a 2-3 minute tennis rally/match video and automatically segment it into individual shots (20+ per clip), classifying each shot type.
- **Input**: Pre-recorded tennis video (side-view or broadcast angle).
- **Output**:
  - Timeline of detected shots with timestamps
  - Shot type classification (forehand, backhand, serve, volley, overhead)
  - Per-shot pose extraction (preparation → swing → follow-through phases)
  - Basic form assessment per shot with skeleton overlay
  - Comparison against reference form (side-by-side skeleton)
- **Technical approach**:
  - Pose estimation: MediaPipe Pose or MMPose for 2D keypoints per frame
  - Shot boundary detection: Use wrist velocity peaks + body rotation changes to detect swing events
  - Shot classification: Rule-based first (backswing side + swing trajectory), then lightweight classifier
  - Phase segmentation: Split each shot into preparation (0.5-1s before contact), contact, follow-through (0.5-1s after)
  - Form scoring: Joint angle comparison vs reference angles at key checkpoints
- **Success criteria**:
  - >85% shot detection accuracy (precision + recall)
  - >80% shot type classification accuracy
  - Meaningful form score that correlates with coach assessment
- **Key decisions**:
  - Camera angle: Start with side-view (captures most biomechanical info)
  - Single player focus (not tracking both players in a rally)
- **Estimated effort**: 2-3 weeks

---

## Stage 2 -- Near Real-Time Post-Shot Feedback

- **Goal**: Process video stream and deliver analysis after each detected shot -- simulating what real-time coaching would feel like.
- **Input**: Video file processed as a stream (simulating live camera).
- **Output**:
  - After each shot: shot type, quality rating (1-5 stars), 1-2 specific tips
  - Example output: "Forehand -- 3/5 -- Good racket preparation, but follow through higher across your body"
  - Accumulated session summary at end
- **Technical approach**:
  - Streaming pose pipeline: process frames in sliding window
  - Shot boundary detection in real-time (trigger analysis on completion)
  - LLM-based feedback generation: send structured pose data to Claude API → get natural language coaching tip
  - Latency target: <3 seconds from shot completion to feedback display
- **Success criteria**:
  - Shot detection works in streaming mode (no future-frame lookahead needed)
  - Feedback is specific and actionable (not generic)
  - Latency <3s from shot end to feedback
- **Estimated effort**: 2 weeks

---

## Stage 3 -- Live iPhone Camera + Audio Feedback

- **Goal**: Use iPhone camera as live input, provide spoken coaching feedback after each shot via audio.
- **Input**: iPhone camera feed (phone mounted on tripod at side of court).
- **Output**: Spoken feedback through phone speaker or AirPods after each shot.
- **Technical approach**:
  - On-device pose estimation: Apple Vision framework (iOS) or MediaPipe
  - On-device shot boundary detection
  - Cloud round-trip for detailed analysis + LLM feedback (or on-device for basic tips)
  - Text-to-speech for audio output (AVSpeechSynthesizer or better TTS)
  - Simple iOS app (Swift/SwiftUI) or Flutter prototype
- **Success criteria**:
  - End-to-end latency <5 seconds (shot end → spoken feedback)
  - Works outdoors in daylight at 3-5 meter distance
  - Audio is clear and not distracting during play
- **Key decisions**:
  - Native iOS (Swift) for lowest latency vs Flutter for cross-platform
  - On-device basic feedback + cloud detailed feedback (hybrid)
- **Estimated effort**: 3 weeks

---

## Stage 4 -- Physics-Grounded Simulation + Synthetic Data

- **Goal**: Build a physics-grounded understanding of tennis biomechanics — not just "does the motion look right" but "what are the actual forces, torques, and energy transfers, and where is the player losing efficiency?"
- **Input**: Pose data from Stages 1-3 + player body measurements.
- **Output**:
  - Per-shot physics analysis: joint torques, ground reaction forces, kinetic chain energy flow
  - Identification of where energy leaks in the kinetic chain (e.g., hip-trunk disconnect losing 30% of power)
  - "Physically optimal" version of the player's stroke (respecting their body dimensions/strength)
  - Synthetic training data with perfect ground truth labels
  - "What-if" visualizations grounded in real physics

### Physics Simulation Architecture (Layered)

No single engine handles everything. The architecture uses three layers:

**Layer 1: Motion Reconstruction (MuJoCo + PHC)**
- Take 2D/3D pose estimates from video
- Retarget onto a physics-based humanoid model in MuJoCo
- PHC (Perpetual Humanoid Control) or similar universal controller ensures the reconstructed motion satisfies Newton's laws, maintains balance, and has proper ground contact
- Output: physically consistent joint trajectories + ground reaction forces + center of mass path
- Key repos: `ZhengyiLuo/PHC`, `google-deepmind/mujoco`

**Layer 2: Biomechanical Analysis (OpenSim / AddBiomechanics)**
- Feed physically-consistent motion into OpenSim's inverse dynamics pipeline
- Compute: individual muscle forces, joint loading, segmental energy transfer
- AddBiomechanics (Stanford) automates model scaling + inverse kinematics + inverse dynamics from motion data
- This is what makes feedback scientifically grounded — "your kinetic chain breaks at the hip, losing 30% of available energy" vs. just "your hip angle is wrong"
- Key tools: `opensim-org/opensim-core`, `addbiomechanics.org`

**Layer 3: Optimal Motion Generation (MJX + Differentiable Physics)**
- MJX (MuJoCo XLA) enables differentiable physics on GPU
- Define objective: maximize racket head speed at contact while minimizing joint torques / metabolic cost
- Constraints: respect the player's joint limits, body dimensions, and estimated strength
- Output: the physically optimal version of THEIR stroke (not a generic ideal — personalized to their body)
- Can also use RL to learn full stroke policies (as done in DeepMind's humanoid soccer work)

### Ball Physics (Custom Module)

Tennis ball aerodynamics need custom implementation regardless of engine:
- Drag coefficient ~0.55 for a tennis ball
- Magnus force (spin-dependent): proportional to spin rate x velocity
- Bounce model varies by surface (hard court, clay, grass) — different CoR and friction
- ITF published specifications for ball physics
- Well-understood physics, ~100-200 lines of code for a good model
- References: Cross, R. "Physics of tennis" (multiple papers); ITF Technical Centre publications

### Musculoskeletal Modeling (MyoSuite)

For deeper muscle-level analysis:
- MyoSuite provides musculoskeletal simulation environments in MuJoCo
- Includes hand, arm, and leg models with realistic muscles
- Can estimate which specific muscles are under/over-activated during a stroke
- Key repo: `MyoHub/myosuite`

### Key References

| Paper/Tool | What It Does | Relevance |
|------------|-------------|-----------|
| PHC (Luo et al., ICCV 2023) | Universal humanoid controller — tracks arbitrary motion in MuJoCo | Motion retargeting from video |
| DeepMind Humanoid Soccer (2022-2024) | RL agents playing soccer with realistic physics | Proves RL can learn complex sports |
| AddBiomechanics (Werling et al., 2023) | Automates OpenSim pipeline from motion data | Biomechanical analysis at scale |
| OpenSim Moco (Dembia et al., 2020) | Optimal control for musculoskeletal models | Finding optimal stroke mechanics |
| Vid2Player (Stanford, 2023) | Extracts controllable physics avatars from tennis video | Tennis-specific motion extraction |
| MaskedMimic (SIGGRAPH Asia 2024) | Physics character control from partial observations | Works with incomplete pose data |
| MyoSuite (NeurIPS 2022) | Musculoskeletal simulation in MuJoCo | Muscle force estimation |
| Nimble Physics / DiffSim (2024) | Differentiable musculoskeletal simulation | Gradient-based stroke optimization |

### Engine Comparison

| Capability | MuJoCo | OpenSim | Isaac Sim | Drake |
|-----------|--------|---------|-----------|-------|
| Rigid body accuracy | High | N/A | Moderate | Very high |
| Muscle/tendon models | Basic (via MyoSuite) | Excellent | None | None |
| RL training | Excellent | None | Good | Limited |
| Differentiable physics | Yes (MJX) | Via Nimble | No | Yes |
| GPU parallelism | Yes (MJX) | No | Excellent | No |
| Ball aerodynamics | Custom needed | None | Custom needed | Custom needed |
| Community/ecosystem | Largest | Large (academic) | Growing | Moderate |

### Synthetic Training Data Pipeline

1. Capture real amateur motion via video -> pose estimation
2. Retarget to MuJoCo humanoid via PHC (now have physics-consistent motion)
3. Vary body parameters (height, limb length, mass) programmatically
4. Run in MJX for GPU-parallel generation of thousands of variants
5. Render via Isaac Sim (photorealistic) or simple skeleton overlay (fast)
6. Each sample has perfect ground truth: joint positions, angles, torques, forces
7. Deliberately introduce specific form errors by modifying joint trajectories
8. Result: large labeled dataset where labels are physically meaningful, not just geometric

- **Success criteria**:
  - Physics analysis reveals insights not visible from pose data alone (e.g., energy leaks, force imbalances)
  - Optimal motion generation produces strokes that are measurably better (higher racket speed, lower joint stress)
  - Synthetic data improves pose model accuracy when added to training set
- **Estimated effort**: 6-8 weeks (R&D heavy, but each layer is independently useful)

---

## Cross-Cutting: Reference Form Comparison

- Build a reference database from Stage 1 onward
- Collect/annotate 5-10 "good form" examples per shot type
- Skeleton overlay comparison: user vs reference
- Joint angle deviation scoring per checkpoint
- This is the CORE value prop -- not just analysis but "here's how to improve"

---

## Cross-Cutting: Scoring System

- Simple scoring from Stage 1: weighted joint angle deviation from reference
- Per-shot score (0-100) + per-checkpoint pass/fail
- Session score: average across shots
- Track improvement over time (even within POC testing)

---

## Technical Stack for POC

| Component | Choice | Why |
|-----------|--------|-----|
| Language | Python | Fastest iteration for ML/CV prototyping |
| Pose estimation | MediaPipe Pose + MMPose (comparison) | MediaPipe for speed, MMPose for accuracy |
| Video processing | OpenCV + FFmpeg | Standard, reliable |
| Shot detection | Custom (scipy signal processing on pose data) | No off-the-shelf solution for this |
| Form analysis | NumPy + custom joint angle math | Straightforward geometry |
| LLM feedback | Claude API (claude-sonnet-4-6) | Natural language coaching from structured data |
| iOS prototype (Stage 3) | Swift + Vision framework | Lowest latency for on-device |
| Visualization | Matplotlib + OpenCV overlay | Quick iteration |
| Data storage | SQLite + JSON files | Simple, local, no infra needed |
| Physics simulation | MuJoCo + MJX (JAX backend) | Best humanoid physics, GPU-parallel via MJX |
| Biomechanical analysis | OpenSim + AddBiomechanics | Muscle forces, joint loading, energy transfer |
| Motion retargeting | PHC (Perpetual Humanoid Control) | Video pose -> physics-consistent humanoid motion |
| Musculoskeletal modeling | MyoSuite (MuJoCo-based) | Muscle-level analysis |
| Ball physics | Custom (Python/NumPy) | Drag, Magnus, spin, surface-specific bounce |
| Synthetic data rendering | MuJoCo viewer + optional Isaac Sim | Fast skeleton overlay or photorealistic |

---

## Video Sources for POC Testing

### Open Datasets (Immediate Use)

| Dataset | What It Has | Best For |
|---------|-------------|----------|
| **Penn Action** | 2,326 clips incl. tennis forehand/serve, with per-frame joint annotations | Pose estimation baseline + ground truth |
| **THETIS** | 55 amateur/semi-pro players doing forehand, backhand, serve | Amateur form analysis (closest to our use case) |
| **UCF101 / UCF Sports** | Tennis swing clips among 101 action categories | Action recognition / shot classification |
| **SportsPose (2023)** | 3D pose data for racket sports via multi-camera markerless mocap | 3D pose reference |
| **TrackNet** | Tennis ball tracking from broadcast video | Ball trajectory (complementary to pose) |

### YouTube Channels with Amateur Tennis Footage

These channels regularly feature real amateur/club players with imperfect form, often with coach analysis:

- **Essential Tennis** (essentialtennis.com) -- 500K+ subscribers, frequent student lesson recordings with before/after breakdowns
- **Intuitive Tennis (Nikola Aracic)** -- coaches club-level players on camera with form corrections
- **Top Tennis Training** -- drills and technique analysis with amateur players showing common mistakes
- **Tennis with Tom (Tom Avery)** -- films amateur students with stroke analysis
- **MyTennisHQ / Jeff Salzenstein** -- viewer-submitted swing analysis (imperfect form + expert critique)
- **Feel Tennis (Tomaz Mencinger)** -- recreational player development, drill footage

**Useful search terms**: "tennis lesson beginner," "tennis swing analysis amateur," "USTA league match," "tennis before and after coaching"

### Recording Our Own Test Data

For the POC, recording 10-20 clips at a local court gives us the most control:
- Fixed side-view angle, consistent distance (3-5m)
- Known skill level of each player
- Can record "good" and "bad" form deliberately for reference comparison
- No licensing concerns

### Can We Generate Synthetic Tennis Video with AI?

**Short answer: Not yet for biomechanical training data.**

Current video generation models (Sora, Veo 2/3, Runway Gen-4, Kling, Cosmos) all fail on tennis:
- Ball teleports, changes size, or follows non-physical arcs
- Rackets morph, bend, or disappear during swings
- Player motion looks plausible but violates the real kinetic chain (legs -> hips -> trunk -> shoulder -> elbow -> wrist)
- Fast athletic movements break temporal consistency
- No way to extract ground truth joint positions from generated video

**Better alternative for synthetic data: 3D engines**

| Approach | Tool | Advantage |
|----------|------|-----------|
| Unity + Perception package | Unity + MoCap data (BVH/FBX) | Perfect ground truth joints, infinite augmentation (lighting, body type, angle), designed for synthetic training data |
| Unreal + MetaHuman | Unreal Engine 5 | Photorealistic rendering, higher visual fidelity |
| Markerless MoCap -> replay | Move.ai, Rokoko, or MediaPipe on real video -> 3D extraction -> replay in engine | Capture real amateur motion, replay with perfect labels |

**Key advantages of 3D engine approach over generative AI:**
- Perfect ground truth joint positions (you placed them)
- Can deliberately generate specific errors (elbow too high, insufficient hip rotation)
- Real physics for ball trajectories
- Domain randomization for robustness

**Recommendation for POC:**
1. Stages 1-3: Use Penn Action + THETIS datasets + 10-20 self-recorded clips
2. Stage 4: Experiment with Unity synthetic data pipeline (not generative AI)
3. Revisit generative AI in 2027+ when physics-aware models mature

---

## Milestones and Timeline

| Week | Milestone |
|------|-----------|
| Week 1-2 | Stage 1: Shot detection + segmentation working on test videos |
| Week 3 | Stage 1: Form analysis + scoring + reference comparison |
| Week 4-5 | Stage 2: Streaming pipeline + LLM feedback integration |
| Week 6-8 | Stage 3: iOS live camera prototype |
| Week 9-10 | Stage 4 Layer 1: MuJoCo + PHC motion reconstruction from pose data |
| Week 11-12 | Stage 4 Layer 2: OpenSim / AddBiomechanics inverse dynamics pipeline |
| Week 13-14 | Stage 4 Layer 3: MJX differentiable physics for optimal motion + ball physics module |
| Week 15-16 | Stage 4: Synthetic data pipeline + integration of physics feedback into coaching |

Total POC timeline: ~16 weeks to validate the full loop including physics-grounded analysis.

---

## What This POC Proves

1. We can automatically understand tennis video (shot detection, classification)
2. We can assess form quality and provide specific, useful feedback
3. This works in real-time on a phone during actual practice
4. We have a path to scaling data and physics understanding via world models

---

## What This POC Does NOT Cover

- Multi-sport (tennis only)
- 3D pose estimation / SMPL body models
- Social features, user accounts, cloud infrastructure
- Production mobile app
- Monetization