@echo off
echo ================================================
echo AI Clip Cutter - Windows Installation Script
echo ================================================
echo.

echo Step 1: Uninstalling old PyTorch (if exists)...
pip uninstall torch torchvision torchaudio -y

echo.
echo Step 2: Installing PyTorch with CUDA 12.1 support...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo Step 3: Installing other dependencies...
pip install -r requirements.txt

echo.
echo Step 4: Installing bitsandbytes for Windows...
pip install bitsandbytes-windows

echo.
echo Step 5: Verifying CUDA installation...
python check_cuda.py

echo.
echo ================================================
echo Installation complete!
echo ================================================
echo.
echo Next steps:
echo 1. For scene/motion detection (no model needed):
echo    python clip_cutter.py --video video.mp4 --mode scene
echo.
echo 2. For AI mode, download model first (one-time):
echo    python download_model.py --cache-dir ./models
echo.
pause
