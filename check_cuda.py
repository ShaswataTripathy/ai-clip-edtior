#!/usr/bin/env python3
"""Check CUDA availability for PyTorch"""

import sys

try:
    import torch
    print("="*50)
    print("PyTorch CUDA Check")
    print("="*50)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.current_device()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print("\n✅ CUDA is working!")
    else:
        print("\n❌ CUDA NOT available!")
        print("\nPossible reasons:")
        print("1. CPU-only PyTorch installed (most common)")
        print("2. NVIDIA GPU drivers not installed")
        print("3. CUDA toolkit version mismatch")
        print("\nTo fix - Install PyTorch with CUDA support:")
        print("\nFor CUDA 11.8:")
        print("  pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        print("\nFor CUDA 12.1:")
        print("  pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("\nCheck your CUDA version with: nvidia-smi")
    print("="*50)

except ImportError:
    print("❌ PyTorch not installed!")
    print("Run: pip install torch torchvision torchaudio")
    sys.exit(1)
