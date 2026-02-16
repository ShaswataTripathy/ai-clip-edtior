"""
Model Downloader Script
Downloads LLaVA model for offline use
Run this once with internet connection to cache the model locally
"""

import os
from pathlib import Path
import logging
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_llava_model(model_name: str = "llava-hf/llava-1.5-7b-hf", cache_dir: str = "./models", quantize: bool = False):
    """
    Download LLaVA model and processor for offline use

    Args:
        model_name: HuggingFace model identifier
        cache_dir: Directory to cache model files
        quantize: Whether to download with quantization (requires bitsandbytes)
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(exist_ok=True)

    logger.info(f"Downloading model: {model_name}")
    logger.info(f"Cache directory: {cache_path.absolute()}")

    # Set cache directory
    os.environ['TRANSFORMERS_CACHE'] = str(cache_path)
    os.environ['HF_HOME'] = str(cache_path)

    try:
        # Download processor
        logger.info("Downloading processor...")
        processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        logger.info("Processor downloaded successfully!")

        # Download model
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if quantize and device == "cuda":
            logger.info("Downloading model with 4-bit quantization config...")
            logger.info("This ensures offline compatibility (this may take a while - ~13GB)...")

            try:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )

                model = LlavaForConditionalGeneration.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    cache_dir=cache_dir,
                    device_map="auto",
                    dtype=torch.float16,
                    low_cpu_mem_usage=True
                )
            except Exception as e:
                logger.warning(f"Quantized download failed: {e}")
                logger.warning("Falling back to standard download (quantization will happen at runtime)")
                model = LlavaForConditionalGeneration.from_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    dtype=torch.float16,
                    low_cpu_mem_usage=True,
                    device_map="auto"
                )
        else:
            logger.info("Downloading model without pre-quantization...")
            logger.info("(Quantization will happen at runtime when you use the model)")
            logger.info("This may take a while - ~13GB...")
            model = LlavaForConditionalGeneration.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                device_map="auto"
            )

        logger.info("Model downloaded successfully!")

        logger.info("\n" + "="*50)
        logger.info("Model download complete!")
        logger.info(f"Model cached in: {cache_path.absolute()}")
        logger.info(f"\nIMPORTANT: When running clip_cutter.py, use:")
        logger.info(f"  --cache-dir {cache_path.absolute()}")
        logger.info("to ensure it uses the cached model offline.")
        logger.info("="*50)

        return True

    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        logger.error("Please check your internet connection and try again.")
        return False


def verify_model_cached(model_name: str = "llava-hf/llava-1.5-7b-hf", cache_dir: str = "./models") -> bool:
    """
    Verify if model is already cached

    Args:
        model_name: HuggingFace model identifier
        cache_dir: Cache directory to check

    Returns:
        True if model is cached, False otherwise
    """
    cache_path = Path(cache_dir)

    if not cache_path.exists():
        return False

    # Check if model files exist
    model_files = list(cache_path.rglob("*.bin")) + list(cache_path.rglob("*.safetensors"))

    if len(model_files) > 0:
        logger.info(f"Model appears to be cached ({len(model_files)} weight files found)")
        return True

    return False


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Download LLaVA model for offline use")
    parser.add_argument(
        "--model",
        type=str,
        default="llava-hf/llava-1.5-7b-hf",
        help="HuggingFace model identifier"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./models",
        help="Directory to cache model files"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if model is cached"
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Download with quantization config (requires bitsandbytes-windows on Windows)"
    )

    args = parser.parse_args()

    logger.info("LLaVA Model Downloader")
    logger.info("="*50)

    if not args.force and verify_model_cached(args.model, args.cache_dir):
        logger.info("Model is already cached!")
        logger.info("Use --force to re-download.")
        return

    logger.info("Starting download...")
    logger.info("This will download ~13GB of data.")
    logger.info("Make sure you have a stable internet connection.")
    logger.info("")

    success = download_llava_model(args.model, args.cache_dir, quantize=args.quantize)

    if success:
        logger.info("\nSetup complete! You can now use the video cutter offline.")
    else:
        logger.error("\nDownload failed. Please try again.")
        exit(1)


if __name__ == "__main__":
    main()
