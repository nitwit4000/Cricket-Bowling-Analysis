# Cricket-Bowling-Analysis

Computer vision-based cricket bowling analysis.

> 🚧 This project is currently a work in progress.

## Overview

Cricket-Bowling-Analysis is a computer vision project designed to analyze cricket
bowling from video, with a particular focus on footage recorded using
smartphones.

The long-term goal is to automatically analyze:

- Bowling speed
- Ball trajectory
- Bounce location
- Line and length
- Pitch geometry
- Other bowling metrics

## Current Approach

The project uses:

- Python
- OpenCV
- YOLO
- NumPy

Custom YOLO models are used to detect cricket-specific objects and
pitch geometry.

## Current Progress

### Phase 1 — Object Detection

- [x] Train custom cricket ball detector
- [x] Detect stumps
- [x] Detect bowling crease
- [x] Detect popping crease
- [x] Experiment with return crease detection

### Phase 2 — Pitch Geometry

- [x] Train pitch geometry detector
- [x] Detect pitch landmarks
- [x] Implement initial homography
- [ ] Generate bird's-eye view
- [ ] Improve landmark extraction
- [ ] Calibrate coordinates to real-world pitch dimensions

### Phase 3 — Ball Analysis

- [x] Detect cricket ball
- [x] Track ball across frames
- [ ] Estimate initial bowling speed
- [ ] Transform ball coordinates using pitch geometry
- [ ] Calculate trajectory
- [ ] Detect bounce
- [ ] Calculate line and length

## Project Structure

```text
cricket-cv/
├── src/
│   ├── ball_tracking.py
│   ├── pitch_detection.py
│   └── homography.py
├── models/
├── data/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
