# 🤝 Contributing to Douyin AI Multimodal Video Studio

Thank you for your interest in contributing to the **Douyin AI Multimodal Video Processing Pipeline & Studio**! This project is an edge-optimized, multimodal AI system fusing Computer Vision, Audio DSP, and MLOps to automate viral short-form video creation.

---

## 📋 Table of Contents
1. [Code of Conduct](#code-of-conduct)
2. [Development Setup](#development-setup)
3. [Architecture Guidelines](#architecture-guidelines)
4. [Running Tests & Quality Assurance](#running-tests--quality-assurance)
5. [Pull Request Workflow](#pull-request-workflow)

---

## 📜 Code of Conduct
We are committed to providing a welcoming, inclusive, and harassment-free experience for everyone. Please be respectful, constructive, and professional in all project communications.

---

## ⚙️ Development Setup

### 1. Clone the repository
```bash
git clone https://github.com/Flive102/DOuyin-Ai-studio.git
cd DOuyin-Ai-studio
```

### 2. Create and activate a Virtual Environment
```bash
python -m venv venv

# On Windows:
.\venv\Scripts\activate

# On Linux / macOS:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🏗️ Architecture Guidelines

The codebase is organized into modular phases:
- `face_pose_3d.py`: 3D Face Pose Estimation & Perspective Homography Warping.
- `smart_camera.py`: 4D Kalman Filter for smooth cinematic camera reframing.
- `smart_lock.py` & `best_frame.py`: Primary Subject Locking & Best-Frame Thumbnail Selector.
- `model_loader.py`: OpenVINO INT8 & ONNX direct acceleration loader.
- `video_quality_gate.py`: 5-metric AI Video Content Filter.
- `pose_fx.py`: Kinematics Joint Velocity Peak Detection & VFX Generator.
- `beat_sync.py`: Audio STFT Spectral Flux, Autocorrelation BPM & Bézier Speed Ramping.
- `video_db.py`: MLOps Video Feature Store in SQLite WAL mode with pHash deduplication.
- `app.py`: Streamlit & Plotly Interactive AI Web Studio.

When contributing:
1. Preserve type hints (`typing` module) and docstrings across all public methods.
2. Ensure new algorithms maintain sub-50ms execution latency for real-time edge compatibility.
3. Protect database operations using thread-local connection pooling in `video_db.py`.

---

## 🧪 Running Tests & Quality Assurance

Every contribution must pass the automated test suites:

```bash
# Run all phase test suites:
python test_phase1.py
python test_phase2.py
python test_phase3.py
python test_phase4.py
python test_phase5.py
python test_phase6.py
python test_phase7.py
python test_phase8_ui.py

# Run comprehensive regression audit:
python test_audit_phase7.py
```

Target: **100% Pass Rate across all 90+ test suites**.

---

## 🚀 Pull Request Workflow

1. Fork the project.
2. Create your feature branch (`git checkout -b feature/amazing-feature`).
3. Commit your changes (`git commit -m "feat: Add support for real-time LUT color grading"`).
4. Push to the branch (`git push origin feature/amazing-feature`).
5. Open a Pull Request with a clear description of the problem solved and test results.

Thank you for helping build the future of AI-powered video automation! 🌟
