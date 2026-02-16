# AI Clip Cutter

**Fully Local, Offline AI-Powered Video Segmentation**

Cut videos into clips using AI vision models (LLaVA 7B) with 4-bit quantization. Perfect for RTX 4070 (8GB VRAM). No internet required after initial setup.

## Features

- **100% Local & Offline** - All processing happens on your machine
- **AI-Powered Analysis** - Uses LLaVA 7B vision-language model
- **Memory Efficient** - 4-bit quantization fits in 8GB VRAM
- **Multiple Cutting Modes**:
  - 🎬 **Scene Detection** - Cut at scene changes
  - 🤖 **AI Prompt** - Cut based on content descriptions
  - 🏃 **Motion Detection** - Cut segments with movement

## Requirements

- NVIDIA GPU with 8GB+ VRAM (tested on RTX 4070)
- CUDA 11.8 or newer
- Python 3.8+
- FFmpeg installed on system
- ~13GB disk space for model

## Installation

### 1. Install System Dependencies

**FFmpeg** (required for video processing):

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install ffmpeg

# Windows (using Chocolatey)
choco install ffmpeg

# macOS
brew install ffmpeg
```

### 2. Create Python Environment

```bash
cd ai-clip-cutter

# Create virtual environment
python -m venv venv

# Activate it
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Model (One-Time, Requires Internet)

```bash
python download_model.py
```

This will download ~13GB of model files to `./models` directory. After this, you can use the tool completely offline.

## Usage

### Scene Detection Mode (Cut at Scene Changes)

Perfect for "cut video whenever frame changes":

```bash
python clip_cutter.py --video input.mp4 --mode scene
```

**Options:**
- `--threshold 27.0` - Lower values = more sensitive (default: 27.0)
- `--threshold 20` - More cuts (detects smaller changes)
- `--threshold 35` - Fewer cuts (only major changes)

### AI Prompt Mode (Content-Based Cutting)

Cut based on visual content:

```bash
python clip_cutter.py --video input.mp4 --mode prompt --prompt "person speaking to camera"
```

**Examples:**
```bash
# Find segments with people
python clip_cutter.py --video input.mp4 --mode prompt --prompt "Does this frame contain people?"

# Find outdoor scenes
python clip_cutter.py --video input.mp4 --mode prompt --prompt "Is this an outdoor scene?"

# Find text/slides
python clip_cutter.py --video input.mp4 --mode prompt --prompt "Does this frame show text or slides?"
```

**Options:**
- `--fps 1.0` - Frames per second to analyze (default: 1.0)
- `--threshold 0.5` - Confidence threshold 0-1 (default: 0.5)

### Motion Detection Mode

Cut segments with movement:

```bash
python clip_cutter.py --video input.mp4 --mode motion
```

**Options:**
- `--threshold 5000` - Motion sensitivity (default: 5000)

## Output

All clips are saved to `./output` directory by default:

```
output/
├── myvideo_clip_001.mp4
├── myvideo_clip_002.mp4
└── myvideo_clip_003.mp4
```

Custom output directory:
```bash
python clip_cutter.py --video input.mp4 --mode scene --output my_clips
```

## Advanced Usage

### Custom Model

Use a different LLaVA model:

```bash
python clip_cutter.py --video input.mp4 --model "llava-hf/llava-v1.6-vicuna-7b-hf"
```

### Disable Quantization (Requires More VRAM)

```bash
python clip_cutter.py --video input.mp4 --no-quantize
```

### Analyze More Frames (Slower but More Accurate)

```bash
python clip_cutter.py --video input.mp4 --mode prompt --prompt "people talking" --fps 2.0
```

## How It Works

### Scene Detection Mode
1. Analyzes video frame-by-frame using histogram comparison
2. Detects significant visual changes
3. Groups frames into scenes
4. Cuts video at scene boundaries using FFmpeg

### AI Prompt Mode
1. Extracts frames at specified FPS
2. Sends each frame to LLaVA model with your prompt
3. Model analyzes visual content and responds
4. Scores frames based on confidence
5. Groups high-scoring frames into segments
6. Cuts video at segment boundaries

### Motion Detection Mode
1. Uses background subtraction to detect movement
2. Groups frames with motion into segments
3. Cuts video to extract motion segments

## Performance

**RTX 4070 (8GB VRAM) Benchmarks:**

| Mode | Speed | VRAM Usage |
|------|-------|------------|
| Scene | ~2x realtime | < 1GB |
| Prompt (1 FPS) | ~0.5x realtime | 4-5GB |
| Motion | ~3x realtime | < 1GB |

## Troubleshooting

### "CUDA out of memory"
- Use scene or motion mode (lighter weight)
- Reduce FPS: `--fps 0.5`
- Enable quantization (default)

### "Model not found"
- Run `python download_model.py` first
- Check `./models` directory exists

### "FFmpeg not found"
- Install FFmpeg system-wide
- Add FFmpeg to PATH

### Clips are too short/long
- **Scene mode**: Adjust `--threshold` (lower = more cuts)
- **Prompt mode**: Adjust `--threshold` (higher = stricter matching)
- **Motion mode**: Adjust `--threshold` (lower = more sensitive)

## Architecture

```
ai-clip-cutter/
├── clip_cutter.py       # Main CLI interface
├── video_processor.py   # LLaVA integration & video cutting
├── scene_detector.py    # Scene change detection
├── download_model.py    # Model downloader
├── requirements.txt     # Python dependencies
└── models/              # Cached models (created after download)
```

## Technical Details

- **Model**: LLaVA 1.5 7B (Vision-Language Model)
- **Quantization**: 4-bit NF4 with double quantization
- **Inference**: FP16 on CUDA
- **Video Processing**: FFmpeg with stream copy (no re-encoding)
- **Scene Detection**: Histogram-based + PySceneDetect

## Examples

### Example 1: Split lecture video at scene changes
```bash
python clip_cutter.py --video lecture.mp4 --mode scene --threshold 25
```

### Example 2: Extract all segments where people are visible
```bash
python clip_cutter.py --video conference.mp4 --mode prompt --prompt "Are there people visible in this frame?"
```

### Example 3: Get action segments from sports video
```bash
python clip_cutter.py --video sports.mp4 --mode motion --threshold 8000
```

## License

MIT License - Feel free to use and modify!

## Credits

- **LLaVA**: Large Language and Vision Assistant (Liu et al.)
- **PySceneDetect**: Scene detection library
- **HuggingFace**: Transformers library
- **bitsandbytes**: Quantization library

## Support

For issues and questions, please check:
1. Ensure FFmpeg is installed
2. Verify CUDA is working: `python -c "import torch; print(torch.cuda.is_available())"`
3. Check model is downloaded: `ls models/`
4. Try scene mode first (simplest, most reliable)

---

**Made for offline, local AI video processing on RTX 4070 8GB** 🎬🤖
