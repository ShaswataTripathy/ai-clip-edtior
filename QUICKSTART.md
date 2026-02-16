# Quick Start Guide

Get started with AI Clip Cutter - **Works 100% Offline!**

## 🚀 Instant Start (No Model Download, 100% Offline)

**Scene Detection** and **Motion Detection** work immediately after installing dependencies - no AI model needed!

### Step 1: Install Dependencies

#### Quick Install (Recommended)

**Windows:**
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# Run automated installer (installs everything with CUDA support)
install_windows.bat
```

**Linux/Mac:**
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Run automated installer
./install_linux.sh
```

#### Manual Install

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install PyTorch with CUDA support (for NVIDIA GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install -r requirements.txt

# Windows only: Install bitsandbytes
pip install bitsandbytes-windows

# Verify CUDA is working
python check_cuda.py
```

### Step 2: Cut Videos (100% Offline - No Downloads)

#### Option A: Scene Detection (No AI, Instant)

```bash
python clip_cutter.py --video your_video.mp4 --mode scene
```

Cuts whenever the scene changes. **Works completely offline, no model download needed!**

#### Option B: Motion Detection (No AI, Instant)

```bash
python clip_cutter.py --video your_video.mp4 --mode motion
```

Cuts segments with motion. **Works completely offline, no model download needed!**

---

## 🤖 AI Mode Setup (Optional - Requires One-Time Download)

Only needed if you want AI-powered content analysis.

### Step 1: Download Model (One-Time, ~13GB, Requires Internet)

```bash
# Downloads model to ./models directory (one-time, with internet)
python download_model.py --cache-dir ./models
```

Grab a coffee ☕ - takes 10-15 minutes on a good connection.

### Step 2: Use AI Mode (100% Offline After Download)

```bash
# AI content analysis - fully offline after model is cached
python clip_cutter.py --video your_video.mp4 \
  --mode prompt \
  --prompt "Are there people in this frame?" \
  --cache-dir ./models \
  --offline
```

The `--offline` flag ensures no internet access is attempted.

---

## 📁 Output

Your clips are in the `output/` directory!

```
output/
├── your_video_clip_001.mp4
├── your_video_clip_002.mp4
└── your_video_clip_003.mp4
```

---

## 🎯 Common Commands (All 100% Offline)

### Scene Detection - More Sensitive
```bash
# Lower threshold = more cuts (detects subtle changes)
python clip_cutter.py --video video.mp4 --mode scene --threshold 20
```

### Scene Detection - Less Sensitive
```bash
# Higher threshold = fewer cuts (only major scene changes)
python clip_cutter.py --video video.mp4 --mode scene --threshold 35
```

### Custom Output Directory
```bash
python clip_cutter.py --video video.mp4 --mode scene --output my_clips
```

### Motion Detection - Custom Threshold
```bash
# Lower threshold = more sensitive to motion
python clip_cutter.py --video video.mp4 --mode motion --threshold 3000
```

### AI Mode - Analyze More Frames (More Accurate, Slower)
```bash
# Requires model downloaded first
python clip_cutter.py --video video.mp4 --mode prompt  --prompt "only when scene changes "   --fps 2.0  --cache-dir ./models   --offline
```

---

## 🔧 Troubleshooting

### "No module named 'scenedetect'"
```bash
pip install scenedetect[opencv]
```

### "FFmpeg not found"
Install FFmpeg:
- **Ubuntu/Debian**: `sudo apt install ffmpeg`
- **Windows**: `choco install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org)
- **Mac**: `brew install ffmpeg`

### "CUDA out of memory" (AI mode only)
- Reduce FPS: `--fps 0.5`
- Use scene/motion mode instead (no VRAM needed)
- Use `--no-quantize` flag (requires 16GB+ VRAM)

### "Model not found" (AI mode only)
```bash
# Download model first with internet connection
python download_model.py --cache-dir ./models

# Then use with --cache-dir flag
python clip_cutter.py --mode prompt --cache-dir ./models --offline
```

### "No internet connection" Error in Offline Mode
Make sure you use both flags:
```bash
--cache-dir ./models --offline
```

---

## 🎯 Quick Reference

| Mode | Offline? | Model Needed? | Command |
|------|----------|---------------|---------|
| **Scene** | ✅ Yes | ❌ No | `--mode scene` |
| **Motion** | ✅ Yes | ❌ No | `--mode motion` |
| **AI Prompt** | ✅ Yes* | ✅ Yes | `--mode prompt --cache-dir ./models --offline` |

*After one-time model download

---

## 📚 Next Steps

Check out [README.md](README.md) for:
- Advanced options
- Performance tuning
- More examples
- Technical details

---

**You're all set! Start cutting videos 100% offline! 🎬**
