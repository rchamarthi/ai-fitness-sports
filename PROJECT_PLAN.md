# AI Fitness & Sports Coaching App — Full Project Plan

*Last updated: March 15, 2026*

---

## 1. Vision & Mission

**Mission:** Democratize athletic skill development so recreational players (Tier 1) can reach trained/developmental (Tier 2) competence — moving from ~3-5% to 20-30% performing at meaningful skill levels.

**Core principles:**
1. Zero equipment — camera-only, no smart balls/sensors/wearables
2. Cross-sport fundamentals — basketball, tennis, soccer, golf, baseball, and more
3. Step-by-step progressive skill building — not just "what's wrong" but "how to build up"
4. Personalized coaching via Player Digital Twin (3D body model + physics simulation)
5. Accessible to all — quality coaching shouldn't depend on income

**Long-term extension:** World models, robotics, embodied AI coaching assistants.

---

## 2. Market Opportunity

| Metric | Value |
|--------|-------|
| AI in Sports market (2025) | $7.6B |
| AI in Sports market (2030 projected) | $27B+ (29% CAGR) |
| Sports coaching market growth | +$4.77B from 2025-2029 (6.2% CAGR) |
| Sports tech deal flow (2025) | $12.5B through October |
| Computer vision segment CAGR | 30%+ (fastest-growing) |
| U.S. adults who played organized sports | 48% in HS/college, vast majority stop structured skill development after |
| Casual sports participants | 77M Americans (Tier 1: active but no structured coaching) |

**Key market gap:** No camera-only, multi-sport, real-time AI coaching app exists today. Every sport-specific app covers one sport. Multi-sport tools require coach involvement. No product delivers autonomous AI coaching across sports using only a phone camera.

---

## 3. Competitive Landscape

### 3.1 Sport-Specific AI Coaching

| App | Sport | Camera-Only | Price | Key Limitation |
|-----|-------|-------------|-------|----------------|
| **SwingVision** | Tennis/Pickleball | Yes (iOS) | $100-300/yr | Single sport, iOS only |
| **HomeCourt** | Basketball | Yes (iOS) | $70/yr | Shooting only, iOS only |
| **Mustard** | Baseball pitching | Yes | Free/premium | Single sport, multi-sport expansion announced 2022 but not shipped |
| **DribbleUp** | Soccer/Basketball | No (smart ball) | $17/mo + $120 HW | Requires proprietary ball |
| **OnForm** | Multi-sport | Yes | $5-29/mo | Coach-dependent, post-session only |
| **Sprongo** | Multi-sport | Yes | Subscription | Post-session analysis, not real-time |

### 3.2 Fitness Form Analysis

| App | Focus | Camera-Only | Price | Key Limitation |
|-----|-------|-------------|-------|----------------|
| **Tempo** | Strength training | No (3D sensors) | $39-59/mo + HW | Expensive hardware |
| **Kaia Health** | Rehab/chronic pain | Yes | Free (B2B2C) | Healthcare only |
| **Kemtai** | Exercise form | Yes | $19/mo | Fitness only, not sports |
| **VAY Sports** | Exercise form | Yes | Subscription | Fitness only, acquired by Bowflex |
| **Exer AI** | Clinical MSK | Yes | B2B enterprise | Clinical focus only |

### 3.3 Professional Biomechanics (Aspirational Benchmark)

| Tool | Price | Hardware | Limitation |
|------|-------|----------|------------|
| **Kinatrax** | Six figures | Multi-camera stadium install | Pro teams only |
| **Dartfish** | $99-599/mo | Any video | Manual annotation, expensive |
| **Hudl Technique** | Free (basic) | Phone | Limited AI, basic tool |

### 3.4 Our Differentiation

| Capability | Us | SwingVision | HomeCourt | Mustard | OnForm |
|-----------|-----|------------|-----------|---------|--------|
| Multi-sport | ✅ | ❌ | ❌ | ❌ | ✅ |
| Camera-only | ✅ | ✅ | ✅ | ✅ | ✅ |
| Real-time feedback | ✅ | ✅ | ✅ | ✅ | ❌ |
| No coach needed | ✅ | ✅ | Partial | ✅ | ❌ |
| 3D body model | ✅ | ❌ | ❌ | Partial | ❌ |
| Physics simulation | ✅ | ❌ | ❌ | ❌ | ❌ |
| Player digital twin | ✅ | ❌ | ❌ | ❌ | ❌ |
| Step-by-step progression | ✅ | ❌ | Partial | ✅ | ❌ |
| Android + iOS | ✅ | ❌ | ❌ | ✅ | ✅ |

---

## 4. Feature List (Phased)

### Phase 1 — MVP (Months 1-4)
> Goal: Validate core loop — record → analyze → feedback — for one sport

- [ ] **Sport: Basketball fundamentals**
  - Shooting form (set shot, free throw)
  - Layup (left and right)
  - Defensive stance
  - Dribbling fundamentals (crossover, between legs)
  - Triple threat position
- [ ] **Video recording** — in-app camera with guide overlay (where to stand, distance)
- [ ] **2D pose estimation** — MediaPipe Pose (33 keypoints), real-time on-device
- [ ] **Form analysis engine** — compare joint angles/timing against reference models
- [ ] **Step-by-step skill breakdown** — each skill decomposed into 3-5 checkpoints
  - e.g., Shooting: feet shoulder-width → knees bent → elbow under ball → follow through → hold finish
- [ ] **Visual feedback** — annotated replay with highlights on correct/incorrect form
- [ ] **Reference demonstrations** — short video clips of proper form for each skill
- [ ] **Skill score** — 0-100 rating per skill based on form match
- [ ] **Progress tracking** — history of scores over time, streaks
- [ ] **User onboarding** — select sport, skill level, goals
- [ ] **Basic player profile** — height, arm span, dominant hand (affects form targets)

### Phase 2 — Multi-Sport + 3D (Months 5-8)
> Goal: Expand sports, introduce 3D modeling

- [ ] **Add Tennis fundamentals**
  - Forehand, backhand, serve, volley, ready position, footwork
- [ ] **Add Soccer fundamentals**
  - Passing (inside foot, outside foot), shooting, trapping, dribbling, heading
- [ ] **3D pose estimation** — Apple Vision (iOS) + cloud SMPL-X fitting
- [ ] **Player Digital Twin v1** — 3D body model from user video
- [ ] **Side-by-side comparison** — user's 3D skeleton vs. ideal form
- [ ] **Personalized targets** — adjust ideal angles based on user's body proportions
- [ ] **Drill sequences** — guided practice sessions (warm-up → drills → cool-down)
- [ ] **AI coaching commentary** — LLM-generated natural language tips based on analysis
- [ ] **Social features** — share progress, challenge friends
- [ ] **Offline mode** — on-device analysis for basic feedback without internet

### Phase 3 — Physics Engine + Advanced Coaching (Months 9-14)
> Goal: Physics-aware coaching, more sports, community

- [ ] **Add Golf, Baseball, Volleyball fundamentals**
- [ ] **Physics simulation (MuJoCo)** — model forces, balance, momentum, energy transfer
- [ ] **"Show me correct" visualization** — render user's own body doing the movement correctly
- [ ] **Biomechanical insights** — force vectors, center of gravity, kinetic chain analysis
- [ ] **Adaptive training plans** — AI generates personalized multi-week progressions
- [ ] **Coach marketplace** — certified coaches can review user videos, add feedback
- [ ] **Team features** — coaches manage multiple athletes, team analytics
- [ ] **Video library** — curated pro athlete demonstrations with pose overlay
- [ ] **Injury prevention** — flag movements that risk common injuries

### Phase 4 — World Models + Platform (Months 15-24)
> Goal: Next-gen capabilities, platform expansion, robotics foundation

- [ ] **World model integration (NVIDIA Cosmos/Genie 3)**
  - Synthetic training data generation for diverse body types
  - Physics-aware video prediction ("what if you adjusted your elbow 10°?")
  - Interactive 3D training environments
- [ ] **Multi-camera support** — combine angles from multiple phones for better 3D
- [ ] **Real-time game analysis** — track form during actual gameplay, not just practice
- [ ] **Sport-specific AI models** — fine-tuned per sport for higher accuracy
- [ ] **AR coaching overlay** — real-time AR guides during practice
- [ ] **Wearable integration** — optional Apple Watch / sensor data for heart rate, acceleration
- [ ] **API / SDK** — let third-party apps integrate our analysis engine
- [ ] **Robotics foundation** — sim-to-real pipeline via NVIDIA Isaac Lab
  - Design data formats compatible with Cosmos fine-tuning
  - Robotic coaching assistant prototype (ball-feeding machine with form feedback)

---

## 5. Technical Architecture

### 5.1 System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      MOBILE APP (Flutter)                     │
│                                                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐ │
│  │ Camera   │  │ On-Device│  │ UI /     │  │ Local DB     │ │
│  │ Module   │→ │ Pose Est.│→ │ Feedback │  │ (SQLite/Hive)│ │
│  │          │  │(MediaPipe)│  │ Display  │  │              │ │
│  └──────────┘  └────┬─────┘  └──────────┘  └──────────────┘ │
│                     │                                         │
└─────────────────────┼─────────────────────────────────────────┘
                      │ (video + keypoints upload)
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    CLOUD BACKEND (GCP)                        │
│                                                               │
│  ┌────────────────┐    ┌────────────────┐                    │
│  │ API Gateway     │    │ Auth Service   │                    │
│  │ (Cloud Run)     │    │ (Firebase Auth)│                    │
│  └───────┬────────┘    └────────────────┘                    │
│          │                                                    │
│  ┌───────▼────────────────────────────────────────────┐      │
│  │              ML Processing Pipeline                 │      │
│  │                                                     │      │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐ │      │
│  │  │ Pose     │  │ SMPL-X   │  │ Movement Compare │ │      │
│  │  │ Extract  │  │ Fitting  │  │ Engine (DTW +    │ │      │
│  │  │ (GPU)    │  │ (GPU)    │  │ learned metrics) │ │      │
│  │  └────┬─────┘  └────┬─────┘  └────────┬─────────┘ │      │
│  │       └──────┬───────┘               │            │      │
│  │              ▼                       │            │      │
│  │  ┌──────────────────┐               │            │      │
│  │  │ Physics Sim      │ ←─────────────┘            │      │
│  │  │ (MuJoCo Cloud)   │                            │      │
│  │  └────────┬─────────┘                            │      │
│  │           ▼                                       │      │
│  │  ┌──────────────────┐                            │      │
│  │  │ Feedback Gen     │                            │      │
│  │  │ (Claude API)     │                            │      │
│  │  └──────────────────┘                            │      │
│  └────────────────────────────────────────────────────┘      │
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │ PostgreSQL + │  │ Cloud Storage│  │ Cloud CDN        │   │
│  │ TimescaleDB  │  │ (Videos)     │  │ (Demo Videos)    │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 5.2 Tech Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| **Mobile framework** | Flutter + native platform channels | Cross-platform with native-speed ML inference via platform channels; Impeller engine matches native perf |
| **On-device pose** | MediaPipe Pose (cross-platform) + Apple Vision (iOS) | 33 keypoints, ~15-30ms latency, production-ready; Apple Vision adds 3D on iOS |
| **3D body model** | SMPL-X (cloud fitting via SMPLest-X) + on-device mesh rendering | Research-to-production; compact params (~100 floats/frame) sent to device |
| **Physics engine** | MuJoCo + MuJoCo Playground (cloud) | Purpose-built for biomechanics, open-source, GPU-accelerated via MJX/JAX |
| **Backend** | GCP Cloud Run + Cloud Functions + Pub/Sub | Event-driven, auto-scaling, pay-per-use |
| **ML pipeline** | GCP Vertex AI (GPU instances) | Managed GPU inference for pose extraction + SMPL fitting |
| **AI feedback** | Claude API | Natural language coaching tips from structured biomechanical data |
| **Database** | PostgreSQL + TimescaleDB | Unified relational + time series; JOIN player metadata with movement data |
| **Cache** | Redis | Session state, recent feedback, leaderboards |
| **Auth** | Firebase Auth | Social login, multi-platform, free tier |
| **Video storage** | GCP Cloud Storage (Standard + Nearline) | Raw video auto-archived after 90 days; pose data kept indefinitely |
| **CDN** | Cloud CDN | Serve reference demonstration videos globally |
| **World models (future)** | NVIDIA Cosmos | Synthetic data, physics-aware prediction, sim-to-real for robotics |
| **Robotics (future)** | NVIDIA Isaac Lab | Sim-to-real pipeline, can use MuJoCo as physics backend |

### 5.3 Data Flow — Core Analysis Loop

```
1. User opens app → selects skill (e.g., "Basketball: Free Throw")
2. App shows reference demo video + step-by-step checklist
3. User records themselves performing the skill
4. On-device: MediaPipe extracts 33 keypoints per frame in real-time
5. Quick on-device feedback: basic angle checks (knees bent? elbow alignment?)
6. Background upload: video + keypoint data → Cloud Storage
7. Cloud pipeline:
   a. High-fidelity pose extraction (GPU)
   b. SMPL-X body fitting (Phase 2+)
   c. Movement comparison vs. reference model (DTW + joint angle diff)
   d. Physics simulation (Phase 3+): force/balance analysis
   e. Feedback generation (Claude API): structured data → coaching tips
8. Push results to device: score, annotated replay, specific tips, next drill
```

### 5.4 Key Technical Decisions

**On-device vs. cloud analysis:**
- On-device (MediaPipe): instant basic feedback — "knees not bent enough" (Phase 1)
- Cloud (SMPL-X + MuJoCo): detailed biomechanical analysis — "your kinetic chain breaks at the hip" (Phase 3)
- Hybrid approach: fast on-device feedback keeps users engaged, cloud analysis adds depth

**Movement comparison approach:**
- Phase 1: Joint angle thresholds (e.g., knee bend > 20° = pass)
- Phase 2: Dynamic Time Warping (DTW) on joint angle time series vs. reference
- Phase 3: Learned similarity metrics trained on annotated form data

**Known technical risks:**
1. MediaPipe accuracy drops with sports equipment (rackets, bats), fast motion, and distance — need sport-specific post-processing filters
2. SMPL-X fitting from monocular video is research-to-production — cloud-only with skeleton fallback
3. Physics simulation for coaching requires biomechanics domain expertise — consider sports science partnerships
4. NVIDIA Cosmos is not sports-ready — treat as future capability, not launch dependency

---

## 6. Data Model (Core Entities)

```
Players
├── id, name, email, auth_id
├── height, weight, arm_span, dominant_hand
├── skill_level (beginner / intermediate / advanced)
└── created_at, updated_at

Sports
├── id, name, icon, description
└── is_active

Skills
├── id, sport_id, name, description, difficulty
├── reference_video_url
├── checkpoints[] (ordered list of form checkpoints)
└── ideal_joint_angles{} (JSON: target angles by body proportion)

Sessions
├── id, player_id, skill_id
├── video_url, duration
├── overall_score (0-100)
├── analysis_status (pending / processing / complete / failed)
└── recorded_at

Checkpoints (per session)
├── id, session_id, checkpoint_id
├── passed (boolean), score (0-100)
├── deviation_details{} (JSON: which joints, how far off)
└── tip (text: specific coaching advice)

PoseKeypoints (TimescaleDB hypertable)
├── timestamp, session_id, frame_number
├── joint_id, x, y, z, confidence
└── (indexed by session_id + timestamp)

PlayerProgress
├── player_id, skill_id
├── best_score, avg_score, attempt_count
├── current_streak, longest_streak
└── last_practiced_at

SMPLParams (Phase 2+)
├── session_id, frame_number
├── body_shape[] (10 floats), body_pose[] (69 floats)
├── global_orient[] (3 floats)
└── fitted_at

PhysicsAnalysis (Phase 3+)
├── session_id
├── force_vectors{}, center_of_gravity_path{}
├── kinetic_chain_breaks[], balance_score
└── analyzed_at
```

---

## 7. Skill Breakdown Example — Basketball Free Throw

```
Skill: Free Throw
Sport: Basketball
Difficulty: Beginner

Checkpoints:
  1. Stance & Balance
     - Feet shoulder-width apart
     - Shooting foot slightly forward
     - Knees slightly bent
     → Check: hip_width ratio, knee_angle > 15°, foot_offset

  2. Ball Grip & Position
     - Ball on fingertips, not palm
     - Shooting hand under ball, guide hand on side
     - Ball at chest/chin level
     → Check: wrist_angle, elbow_position relative to shoulder

  3. Elbow Alignment
     - Shooting elbow directly under the ball
     - Elbow forms ~90° angle
     - Elbow aligned with knee and foot
     → Check: elbow_angle ≈ 90°, elbow-knee-foot vertical alignment

  4. Upward Motion
     - Legs and arms extend together
     - Smooth, continuous motion
     - Ball released at top of reach
     → Check: knee_extension_timing vs arm_extension_timing, release_height

  5. Follow Through
     - Wrist snaps forward (gooseneck)
     - Fingers point toward basket
     - Hold follow-through position
     → Check: wrist_flexion_angle, hand direction, hold_duration > 0.5s

Progressive Drills:
  Level 1: Wall shooting (2 ft from wall, focus on form only)
  Level 2: Close-range shots (3 ft from basket)
  Level 3: Free throw line
  Level 4: Free throw with game pressure (timed, consecutive makes)
```

---

## 8. Monetization Strategy

| Tier | Price | Features |
|------|-------|----------|
| **Free** | $0 | 1 sport, 2 skills, 5 analyses/month, basic feedback |
| **Pro** | $9.99/mo or $79.99/yr | All sports & skills, unlimited analyses, 3D model, drill plans, progress tracking |
| **Family** | $14.99/mo or $119.99/yr | Pro for up to 5 profiles |
| **Coach** | $29.99/mo or $249.99/yr | Team management (up to 25 athletes), coach review tools, bulk video analysis |
| **Enterprise/API** | Custom | White-label, API access, custom sport models |

**Comparable pricing in market:**
- HomeCourt Plus: $8/mo
- SwingVision Pro: $150/yr
- Kemtai Premium: $19/mo
- OnForm Coach: $29/mo

---

## 9. Development Roadmap

### Phase 1 — MVP (Months 1-4)

| Month | Focus | Deliverables |
|-------|-------|-------------|
| **Month 1** | Foundation | Flutter app scaffold, camera module, MediaPipe integration, GCP backend setup, data model, Firebase auth |
| **Month 2** | Core analysis | Form analysis engine, joint angle comparison, basketball skill definitions (5 skills), reference video recording |
| **Month 3** | Feedback & UX | Annotated replay view, step-by-step checkpoint UI, skill scoring, progress dashboard, onboarding flow |
| **Month 4** | Polish & launch | Cloud pipeline (video upload → analysis → results), offline basic mode, TestFlight/Play Store beta, landing page |

**MVP success criteria:**
- Users can record a basketball free throw and get actionable form feedback in <30 seconds
- Form analysis accuracy >80% agreement with expert coach assessment
- 100 beta users, >50% week-2 retention

### Phase 2 — Multi-Sport + 3D (Months 5-8)

| Month | Focus | Deliverables |
|-------|-------|-------------|
| **Month 5** | Tennis skills | 5 tennis fundamental skills, sport selection UI, sport-specific pose filters |
| **Month 6** | Soccer skills + 3D | 5 soccer skills, SMPL-X cloud pipeline, 3D skeleton viewer |
| **Month 7** | Digital Twin v1 | Player body model from video, personalized angle targets, side-by-side 3D comparison |
| **Month 8** | AI coaching + social | Claude API integration for natural language tips, drill sequences, share/challenge features, Pro tier launch |

### Phase 3 — Physics + Advanced (Months 9-14)

| Month | Focus | Deliverables |
|-------|-------|-------------|
| **Month 9-10** | Physics engine | MuJoCo integration, force/balance analysis, "show me correct" 3D visualization |
| **Month 11-12** | More sports + plans | Golf, baseball, volleyball skills; adaptive training plans; injury prevention flags |
| **Month 13-14** | Coach platform | Coach marketplace, team management, bulk analysis, Coach tier launch |

### Phase 4 — World Models + Platform (Months 15-24)

| Month | Focus | Deliverables |
|-------|-------|-------------|
| **Month 15-18** | World model R&D | Cosmos integration for synthetic data, physics-aware prediction prototypes, multi-camera |
| **Month 19-21** | Platform | API/SDK for third parties, AR coaching overlay, real-time game analysis |
| **Month 22-24** | Robotics foundation | Isaac Lab integration, sim-to-real pipeline design, robotic coaching assistant prototype |

---

## 10. Team & Skills Needed

| Role | Phase | Key Skills |
|------|-------|------------|
| **Mobile engineer (Flutter)** | 1+ | Flutter, platform channels, camera APIs |
| **ML engineer** | 1+ | Pose estimation, MediaPipe, PyTorch, SMPL |
| **Backend engineer** | 1+ | GCP, Cloud Run, Pub/Sub, PostgreSQL |
| **Sports science advisor** | 1+ | Biomechanics, coaching methodology, skill decomposition |
| **UI/UX designer** | 1+ | Mobile design, video UI, data visualization |
| **Physics/simulation engineer** | 3+ | MuJoCo, JAX, biomechanical modeling |
| **3D graphics engineer** | 2+ | SMPL rendering, WebGL/Metal/Vulkan |
| **Robotics engineer** | 4 | Isaac Lab, sim-to-real, hardware |

**Minimal viable team (Phase 1):** 2-3 engineers (1 mobile, 1 ML/backend, 1 full-stack) + sports science advisor (part-time/contract).

---

## 11. Key Metrics

| Metric | Phase 1 Target | Phase 2 Target | Phase 3 Target |
|--------|---------------|---------------|---------------|
| Beta users | 100 | 1,000 | 10,000 |
| Week-2 retention | 50% | 55% | 60% |
| Analyses per user/week | 3 | 5 | 7 |
| Form accuracy vs expert | 80% | 85% | 90% |
| Sports supported | 1 | 3 | 6 |
| Skills per sport | 5 | 5 | 8-10 |
| Analysis latency (on-device) | <2s | <2s | <1s |
| Analysis latency (cloud detailed) | <30s | <15s | <10s |
| MRR | — | $5K | $50K |

---

## 12. Risks & Mitigations

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|------------|
| MediaPipe accuracy insufficient for sports | High | Medium | Sport-specific post-processing; temporal smoothing; fallback to cloud-only analysis |
| SMPL-X fitting too slow/expensive for scale | Medium | Medium | Skeleton-only fallback; batch processing during off-peak; cache body shape params (only fit once per user) |
| Multi-sport generalization is technically hard | High | High | Start with one sport, prove the framework, then expand; modular skill definition system |
| Cold start — no reference data for all body types | Medium | Medium | Partner with coaches for initial reference videos; synthetic data via world models |
| User adoption — hard to change behavior | High | Medium | Gamification, streaks, social proof; focus on quick wins (visible improvement in 1 week) |
| Biomechanics expertise gap | Medium | High | Advisory board of sports scientists; partner with university kinesiology programs |
| Cosmos/world models not production-ready for sports | Low (Phase 4) | High | Not a launch dependency; treat as R&D; use proven stack for Phases 1-3 |

---

## 13. Future Vision — World Models & Robotics

### Near-term (Phase 4, Months 15-18)
- Use NVIDIA Cosmos to generate **synthetic training data** — diverse body types, lighting conditions, camera angles
- Fine-tune world models on sports movement data for **physics-aware video prediction**
- "What would happen if you adjusted your elbow 10°?" → generated video showing the result

### Medium-term (Months 19-24)
- **Interactive 3D training environments** — step into a virtual court/field with AI coaching
- **Multi-camera fusion** — combine angles from 2-3 phones for true 3D reconstruction
- **Real-time game analysis** — live form tracking during actual gameplay

### Long-term (Year 3+)
- **Robotic coaching assistants** — ball-feeding machines that adjust based on player's skill level and form
- **Sim-to-real pipeline** — train robotic behaviors in MuJoCo/Isaac, transfer to physical robots
- **Embodied AI coaching** — robots that can demonstrate movements and physically guide form
- **Sports digital twin platform** — any sport, any skill, any player, fully modeled in 3D with physics
- **Data formats designed for Cosmos compatibility** — video + pose pairs stored for future fine-tuning

---

## 14. References & Resources

### Pose Estimation
- [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [AthletePose3D — CVPR 2025](https://github.com/calvinyeungck/AthletePose3D)
- [Commercial Vision Sensors for Sports (Frontiers)](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1649330/full)

### 3D Body Models
- [SMPL-X](https://smpl-x.is.tue.mpg.de/)
- [SMPLest-X (2025)](https://arxiv.org/html/2501.09782v1)
- [MoRF: Mobile Realistic Fullbody Avatars](https://arxiv.org/html/2303.10275v2)

### Physics Simulation
- [MuJoCo](https://mujoco.org/)
- [MuJoCo Playground](https://playground.mujoco.org/)
- [HumanoidOlympics](https://openreview.net/forum?id=pblB72EmrM)

### World Models
- [NVIDIA Cosmos](https://www.nvidia.com/en-us/ai/cosmos/)
- [DeepMind Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/)
- [World Labs Marble](https://www.worldlabs.ai/)
- [Embodied World Models Survey](https://arxiv.org/abs/2510.16732)

### Robotics
- [NVIDIA Isaac Lab](https://developer.nvidia.com/isaac/lab)

### Market Data
- [AI in Sports Market — Grand View Research](https://www.grandviewresearch.com/industry-analysis/ai-sports-market-report)
- [Participant Classification Framework (IJSPP)](https://journals.humankinetics.com/view/journals/ijspp/17/2/article-p317.xml)
- [Sports Tech Funding 2025](https://newsletter.sportstechx.com/p/156-final-countdown-global-sports-tech-vc-report-2025)
