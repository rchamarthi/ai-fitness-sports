# Features Tracker

*Last updated: March 21, 2026*

This document tracks every feature from plan to production. Each feature maps to a PR that can be independently validated and merged.

---

## Sports Coverage

### Tier 1 — High Feasibility (side/front camera, clear full-body visibility)

| Sport | Key Skills | Camera Angle | Pose Difficulty | Status |
|-------|-----------|--------------|-----------------|--------|
| **Tennis** | Forehand, backhand, serve, volley, footwork | Side view | Medium — fast racket arm, occlusion | In Progress |
| **Golf** | Full swing, putting, chipping, stance | Side/rear view | Easy — slow, predictable motion | Planned |
| **Basketball** | Shooting form, layup, defensive stance, free throw | Side/front | Easy — large movements, upright | Planned |
| **Yoga/Pilates** | Poses, transitions, alignment | Front/side | Easy — slow, static holds | Planned |
| **Weightlifting** | Squat, deadlift, bench press, overhead press | Side view | Easy — slow, sagittal plane | Planned |
| **Martial Arts/Boxing** | Punches, kicks, stance, combos | Front/side | Medium — fast strikes | Planned |
| **Dance** | Positions, turns, alignment, routines | Front/side | Medium — full body coordination | Planned |

### Tier 2 — Medium Feasibility (some occlusion or speed challenges)

| Sport | Key Skills | Camera Angle | Pose Difficulty | Status |
|-------|-----------|--------------|-----------------|--------|
| **Baseball/Softball** | Pitching, batting, fielding stance | Side view | Medium — bat occlusion, fast motion | Planned |
| **Soccer** | Shooting, passing, dribbling, heading | Side/rear | Medium — ball at feet, lower body focus | Planned |
| **Volleyball** | Serve, spike, set, dig, block | Side/front | Medium — jumping, fast arms | Planned |
| **Cricket** | Bowling, batting, fielding | Side view | Medium — similar to baseball | Planned |
| **Badminton** | Smash, clear, drop, footwork | Side/rear | Medium — very fast racket | Planned |
| **Table Tennis** | Forehand, backhand, serve, footwork | Front/side | Hard — small movements, wrist-dominant | Planned |
| **Track & Field** | Sprint form, hurdles, throws, jumps | Side view | Easy-Medium — depends on event | Planned |

### Tier 3 — Lower Feasibility (significant challenges)

| Sport | Key Skills | Camera Angle | Pose Difficulty | Status |
|-------|-----------|--------------|-----------------|--------|
| **Swimming** | Stroke form, turns | Underwater/above | Hard — water distortion, partial body | Future |
| **Gymnastics** | Routines, tumbling, apparatus | Multiple angles | Hard — inversions, fast rotation | Future |
| **Rock Climbing** | Body positioning, route efficiency | Front view | Hard — wall occlusion, unusual poses | Future |
| **Skating/Hockey** | Stride, shooting, stops | Side view | Hard — speed, equipment occlusion | Future |

### Sports That Benefit Most from Drone/Aerial View

Some sports are better analyzed from above or benefit from multi-angle capture for highlights and tactics:

| Sport | Why Aerial Helps | Use Case |
|-------|-----------------|----------|
| **Tennis** | Court coverage, movement patterns, serve toss angle | Tactical replay + highlights from above |
| **Soccer** | Formation, positioning, runs, spatial awareness | Team tactics + individual movement heatmaps |
| **Basketball** | Court spacing, pick-and-roll execution, defensive rotation | Play analysis + individual highlights |
| **Golf** | Swing path from above, club face angle, approach lines | Top-down swing analysis + course strategy |
| **Track & Field** | Lane positioning, stride patterns, relay handoffs | Sprint form + field event trajectories |
| **Volleyball** | Court positioning, set trajectories, attack angles | Team formation + play breakdown |
| **Cricket** | Field placement, bowling line/length, running between wickets | Tactical analysis + highlights |
| **Baseball/Softball** | Pitch location, fielder positioning, base running paths | Defensive alignment + batting highlights |

---

## Feature Levels

### Level 0 — Core Infrastructure
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Project scaffolding + config | `feature/level-0-project-scaffold` | N/A | Done |
| Pose extraction (MediaPipe) | `feature/level-0-pose-extraction` | Unit: extract from test video, check shape/detection rate | Done |
| Skeleton overlay renderer | `feature/level-0-skeleton-overlay` | Visual: overlay matches player movement | Done |
| Missing frame interpolation | `feature/level-0-interpolation` | Unit: fills gaps <=5 frames, leaves larger gaps | Done |
| Video download helper | `feature/level-0-video-download` | Manual: downloads and saves correctly | Done |

### Level 1 — Tennis Shot Detection
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Joint angle math utilities | `feature/level-1-joint-angles` | Unit: known angles computed correctly | Planned |
| Wrist velocity signal extraction | `feature/level-1-wrist-velocity` | Unit: velocity peaks at swing moments | Planned |
| Shot boundary detection | `feature/level-1-shot-detection` | Integration: detects >85% of shots in test video | Planned |
| Shot timeline visualization | `feature/level-1-shot-timeline` | Visual: timeline matches manual count | Planned |

### Level 2 — Tennis Shot Classification
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Forehand vs backhand classifier | `feature/level-2-fh-bh-classify` | Unit: >80% accuracy on labeled test shots | Planned |
| Serve detection | `feature/level-2-serve-detect` | Unit: identifies serves by wrist height pattern | Planned |
| Shot phase segmentation (prep/contact/follow-through) | `feature/level-2-phase-segment` | Unit: phases align with visual inspection | Planned |

### Level 3 — Form Analysis + Scoring
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Tennis reference angles database | `feature/level-3-reference-angles` | Unit: all shot types have defined checkpoints | Planned |
| Form deviation scoring | `feature/level-3-form-scoring` | Unit: good form scores > bad form; score range 0-100 | Planned |
| Per-shot form report generation | `feature/level-3-form-report` | Integration: generates report card per shot with tips | Planned |
| Angle time-series plots | `feature/level-3-angle-plots` | Visual: plots show angles with reference bands | Planned |
| End-to-end pipeline (run_pipeline.py) | `feature/level-3-full-pipeline` | Integration: video in -> full analysis JSON + visuals out | Planned |

### Level 4 — Real-Time Feedback
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Streaming pose pipeline | `feature/level-4-streaming-pose` | Unit: processes frames without future lookahead | Planned |
| Real-time shot detection (no lookahead) | `feature/level-4-rt-shot-detect` | Unit: detects shots within 0.5s of completion | Planned |
| LLM coaching feedback (Claude API) | `feature/level-4-llm-feedback` | Integration: structured data -> actionable tip in <2s | Planned |
| Session summary generation | `feature/level-4-session-summary` | Integration: aggregates per-shot reports into session view | Planned |

### Level 5 — Live Camera (iOS)
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| iOS camera capture (Swift/Vision) | `feature/level-5-ios-camera` | Manual: captures and displays camera feed | Planned |
| On-device pose estimation | `feature/level-5-ios-pose` | Manual: skeleton overlay in real-time | Planned |
| On-device shot detection | `feature/level-5-ios-shot-detect` | Manual: triggers after each swing | Planned |
| Audio feedback (TTS) | `feature/level-5-audio-feedback` | Manual: speaks tip after each shot, <5s latency | Planned |

### Level 6 — Multi-Sport Framework
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Sport-agnostic skill definition schema | `feature/level-6-skill-schema` | Unit: schema validates for tennis + 2 new sports | Planned |
| Golf swing analysis | `feature/level-6-golf` | Integration: detects swing phases, scores form | Planned |
| Basketball shooting analysis | `feature/level-6-basketball` | Integration: detects shot, scores form | Planned |
| Sport selection + routing | `feature/level-6-sport-router` | Unit: selects correct analyzer per sport | Planned |

### Level 7 — 3D Pose + Digital Twin
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| 3D pose estimation (SMPL-X fitting) | `feature/level-7-3d-pose` | Unit: produces 3D mesh from 2D video | Planned |
| Player body model (digital twin) | `feature/level-7-digital-twin` | Unit: body proportions match input measurements | Planned |
| Side-by-side 3D comparison | `feature/level-7-3d-comparison` | Visual: user skeleton vs reference in 3D | Planned |
| Personalized angle targets | `feature/level-7-personalized` | Unit: targets adjust based on body proportions | Planned |

### Level 8 — Physics Simulation
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| MuJoCo humanoid setup | `feature/level-8-mujoco-setup` | Unit: humanoid model loads and steps | Planned |
| Motion retargeting (PHC) | `feature/level-8-motion-retarget` | Unit: video pose -> physics-consistent motion | Planned |
| Inverse dynamics (OpenSim) | `feature/level-8-inverse-dynamics` | Unit: computes joint torques from motion | Planned |
| Kinetic chain energy analysis | `feature/level-8-energy-analysis` | Unit: identifies energy leaks in chain | Planned |
| Ball physics module | `feature/level-8-ball-physics` | Unit: trajectory with spin/drag matches known data | Planned |
| Optimal motion generation (MJX) | `feature/level-8-optimal-motion` | Integration: generates improved stroke for player | Planned |

### Level 9 — AI Coaching Intelligence
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Structured data -> coaching prompt | `feature/level-9-coaching-prompt` | Unit: prompt includes all relevant analysis data | Planned |
| Progressive drill recommendations | `feature/level-9-drill-recs` | Unit: drills match identified weaknesses | Planned |
| Multi-session progress tracking | `feature/level-9-progress` | Integration: tracks scores over time, detects trends | Planned |
| Adaptive training plans | `feature/level-9-training-plans` | Integration: generates personalized multi-week plan | Planned |

### Level 10 — Synthetic Data + World Models
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Unity synthetic data pipeline | `feature/level-10-unity-synth` | Unit: generates labeled frames with ground truth | Planned |
| Domain randomization (body types, lighting) | `feature/level-10-domain-random` | Unit: output varies across specified dimensions | Planned |
| Error injection (deliberate form errors) | `feature/level-10-error-inject` | Unit: injected errors detected by form analyzer | Planned |
| Cosmos/world model evaluation | `feature/level-10-world-model-eval` | Research: document generation quality for sports | Planned |

### Level 11 — Drone / Multi-Angle Capture
| Feature | PR | Tests | Status |
|---------|----|----|--------|
| Drone SDK integration (DJI Mini / Tello) | `feature/level-11-drone-sdk` | Unit: connect, takeoff, stream video, land | Planned |
| Autonomous follow mode (track player) | `feature/level-11-drone-follow` | Integration: drone tracks player around court | Planned |
| Multi-angle session recording | `feature/level-11-multi-angle` | Integration: drone + phone capture synced by timestamp | Planned |
| Aerial pose estimation | `feature/level-11-aerial-pose` | Unit: detect player pose from top-down/angled drone view | Planned |
| Multi-angle 3D reconstruction | `feature/level-11-3d-from-angles` | Integration: fuse phone side-view + drone aerial into better 3D | Planned |
| Highlight reel generation | `feature/level-11-highlights` | Integration: auto-select best shots, compile multi-angle highlight video | Planned |
| Movement heatmap from aerial view | `feature/level-11-heatmap` | Unit: generate court coverage heatmap from drone footage | Planned |
| Tactical analysis (court positioning) | `feature/level-11-tactical` | Integration: analyze positioning patterns, suggest improvements | Planned |

**Drone hardware targets (lightweight, consumer-grade):**
- DJI Mini 4 Pro (~250g, 4K, ActiveTrack, no FAA registration needed under 250g)
- DJI Tello (for dev/testing — cheap, has SDK, indoor-safe)
- Future: custom lightweight drone optimized for court sports

**Key drone considerations:**
- Indoor vs outdoor (most courts are outdoor, but some sports are indoor)
- Battery life (~30-45 min for DJI Mini = one practice session)
- Noise level (shouldn't distract players)
- Safety (lightweight drones, geofencing around court)
- Regulations (sub-250g avoids most FAA restrictions in the US)
- Weather (wind limits for lightweight drones)

---

## PR Workflow

Each PR follows this process:

1. **Branch**: `feature/level-X-description` from `main`
2. **Implementation**: Code changes + test cases
3. **Tests**: All existing tests pass + new tests for the feature
4. **Update FEATURES.md**: Mark feature status as "Done"
5. **Review**: Validate acceptance criteria
6. **Merge**: Squash merge to `main`

## Dependencies

```
Level 0 (infra) ─────────────────────────────────────────────────────────────
    |
Level 1 (shot detection) ───────────────────────────────────────────────────
    |
Level 2 (classification) ───────────────────────────────────────────────────
    |
Level 3 (form analysis) ───── Level 6 (multi-sport) ───────────────────────
    |                              |
Level 4 (real-time) ──────── Level 7 (3D pose) ────── Level 8 (physics) ──
    |                              |                        |
Level 5 (iOS live) ──────── Level 9 (AI coaching) ── Level 10 (synth data)
                                   |
                             Level 11 (drone/multi-angle)
                               depends on: Level 5 (iOS) + Level 7 (3D pose)
```

Levels 6-10 can be worked on in parallel once Level 3 is complete.
Level 5 (iOS) depends on Level 4 (real-time) but can start in parallel.
Level 11 (drone) depends on Level 5 (live camera) for sync + Level 7 (3D pose) for multi-angle fusion.
Drone highlight reel can start earlier (after Level 3) as it only needs shot detection + classification.
