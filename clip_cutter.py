#!/usr/bin/env python3
"""
AI Clip Cutter - Main CLI Interface
Fully local, offline AI-powered video segmentation
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Optional
import os

# Import scene detector (doesn't use transformers/HF, safe to import early)
from scene_detector import SceneDetector, MotionDetector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ClipCutter:
    """Main application class"""

    def __init__(
        self,
        model_name: str = "llava-hf/llava-1.5-7b-hf",
        cache_dir: Optional[str] = None,
        quantize: bool = True,
        offline: bool = False
    ):
        """
        Initialize ClipCutter

        Args:
            model_name: HuggingFace model identifier
            cache_dir: Model cache directory
            quantize: Use 4-bit quantization
            offline: Only use cached models (no internet access)
        """
        if cache_dir:
            # Convert to absolute path
            cache_dir_abs = str(Path(cache_dir).absolute())
            os.environ['TRANSFORMERS_CACHE'] = cache_dir_abs
            os.environ['HF_HOME'] = cache_dir_abs
            logger.info(f"Using model cache: {cache_dir_abs}")

        logger.info("Initializing AI Clip Cutter...")
        # Lazy load AI model only when needed
        self.model_name = model_name
        self.quantize = quantize
        self.offline = offline
        self.analyzer = None
        self.processor = None
        self.scene_detector = SceneDetector()
        self.motion_detector = MotionDetector()
        logger.info("Ready!")

    def _ensure_ai_loaded(self):
        """Lazy load the AI model only when needed for prompt mode"""
        if self.analyzer is None:
            # Import video_processor here (after HF_HUB_OFFLINE is set in main)
            from video_processor import LLaVAVideoAnalyzer, VideoProcessor

            logger.info("Loading AI model for prompt analysis...")
            self.analyzer = LLaVAVideoAnalyzer(
                model_name=self.model_name,
                quantize=self.quantize,
                offline=self.offline
            )
            self.processor = VideoProcessor(self.analyzer)

    def _cut_video_segments(
        self,
        input_video: str,
        segments: list,
        output_dir: str = "output"
    ) -> list:
        """
        Cut video into segments using FFmpeg (no AI needed)

        Args:
            input_video: Path to input video
            segments: List of VideoSegment objects
            output_dir: Directory to save output clips

        Returns:
            List of output file paths
        """
        # Import VideoSegment here to avoid circular dependency issues
        from video_processor import VideoSegment

        import ffmpeg

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        output_files = []
        input_name = Path(input_video).stem

        for idx, segment in enumerate(segments):
            output_file = output_path / f"{input_name}_clip_{idx+1:03d}.mp4"

            logger.info(f"Cutting segment {idx+1}: {segment.start_time:.2f}s - {segment.end_time:.2f}s")

            try:
                stream = ffmpeg.input(input_video, ss=segment.start_time, to=segment.end_time)
                stream = ffmpeg.output(stream, str(output_file), c='copy', avoid_negative_ts='make_zero')
                ffmpeg.run(stream, overwrite_output=True, quiet=True)

                output_files.append(str(output_file))
                logger.info(f"  Saved to: {output_file}")
            except Exception as e:
                logger.error(f"  Error cutting segment: {e}")

        return output_files

    def cut_by_prompt(
        self,
        video_path: str,
        prompt: str,
        output_dir: str = "output",
        fps: float = 1.0,
        threshold: float = 0.5
    ) -> list:
        """
        Cut video based on AI analysis of prompt

        Args:
            video_path: Path to input video
            prompt: Description of what to look for
            output_dir: Output directory for clips
            fps: Frames per second to analyze
            threshold: Confidence threshold

        Returns:
            List of output file paths
        """
        # Load AI model only when needed
        self._ensure_ai_loaded()

        logger.info(f"Processing video with prompt: '{prompt}'")

        # Analyze video
        segments = self.processor.analyze_video(
            video_path=video_path,
            prompt=prompt,
            fps=fps,
            threshold=threshold
        )

        if not segments:
            logger.warning("No matching segments found!")
            return []

        # Cut video
        output_files = self._cut_video_segments(
            input_video=video_path,
            segments=segments,
            output_dir=output_dir
        )

        return output_files

    def cut_by_scenes(
        self,
        video_path: str,
        output_dir: str = "output",
        method: str = "content",
        threshold: float = 27.0
    ) -> list:
        """
        Cut video at scene changes

        Args:
            video_path: Path to input video
            output_dir: Output directory for clips
            method: Detection method ("content" or "adaptive")
            threshold: Scene detection threshold

        Returns:
            List of output file paths
        """
        # Import VideoSegment here
        from video_processor import VideoSegment

        logger.info("Detecting scene changes...")

        detector = SceneDetector(method=method, threshold=threshold)
        scenes = detector.detect_scenes(video_path)

        if not scenes:
            logger.warning("No scene changes detected!")
            return []

        # Convert to VideoSegment objects
        segments = [
            VideoSegment(
                start_time=start,
                end_time=end,
                score=1.0,
                description=f"Scene {idx+1}"
            )
            for idx, (start, end) in enumerate(scenes)
        ]

        # Cut video
        output_files = self._cut_video_segments(
            input_video=video_path,
            segments=segments,
            output_dir=output_dir
        )

        return output_files

    def cut_by_motion(
        self,
        video_path: str,
        output_dir: str = "output",
        threshold: float = 5000,
        min_duration: float = 2.0
    ) -> list:
        """
        Cut video segments with motion

        Args:
            video_path: Path to input video
            output_dir: Output directory for clips
            threshold: Motion detection threshold
            min_duration: Minimum motion duration

        Returns:
            List of output file paths
        """
        # Import VideoSegment here
        from video_processor import VideoSegment

        logger.info("Detecting motion segments...")

        detector = MotionDetector(threshold=threshold)
        motion_segments = detector.detect_motion_segments(
            video_path=video_path,
            min_motion_duration=min_duration
        )

        if not motion_segments:
            logger.warning("No motion detected!")
            return []

        # Convert to VideoSegment objects
        segments = [
            VideoSegment(
                start_time=start,
                end_time=end,
                score=1.0,
                description=f"Motion segment {idx+1}"
            )
            for idx, (start, end) in enumerate(motion_segments)
        ]

        # Cut video
        output_files = self._cut_video_segments(
            input_video=video_path,
            segments=segments,
            output_dir=output_dir
        )

        return output_files


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="AI-powered video clip cutter (fully local, no internet required after setup)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Cut video at scene changes
  python clip_cutter.py --video input.mp4 --mode scene

  # Cut video based on content description
  python clip_cutter.py --video input.mp4 --mode prompt --prompt "person talking"

  # Cut segments with motion
  python clip_cutter.py --video input.mp4 --mode motion

  # Custom scene detection threshold (more sensitive)
  python clip_cutter.py --video input.mp4 --mode scene --threshold 20
        """
    )

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video file"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["scene", "prompt", "motion"],
        default="scene",
        help="Cutting mode: scene (detect scene changes), prompt (AI content analysis), motion (detect movement)"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        help="Prompt for AI analysis (required for prompt mode)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory for clips (default: output)"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Frames per second to analyze in prompt mode (default: 1.0)"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=27.0,
        help="Detection threshold - scene mode: 27.0 (lower=more sensitive), prompt mode: 0.5 (confidence)"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="llava-hf/llava-1.5-7b-hf",
        help="HuggingFace model identifier (default: llava-hf/llava-1.5-7b-hf)"
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./models",
        help="Model cache directory (default: ./models)"
    )

    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Disable 4-bit quantization (requires more VRAM)"
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Offline mode - only use cached models, no internet access (requires model already downloaded)"
    )

    args = parser.parse_args()

    # CRITICAL: Set offline mode BEFORE importing any transformers/HF libraries
    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        logger.info("Offline mode enabled - no internet connections will be made")

    # Validate inputs
    if not Path(args.video).exists():
        logger.error(f"Video file not found: {args.video}")
        sys.exit(1)

    if args.mode == "prompt" and not args.prompt:
        logger.error("--prompt is required when using prompt mode")
        sys.exit(1)

    # Initialize cutter
    try:
        cutter = ClipCutter(
            model_name=args.model,
            cache_dir=args.cache_dir,
            quantize=not args.no_quantize,
            offline=args.offline
        )
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        logger.error("Make sure you've run download_model.py first!")
        sys.exit(1)

    # Process video
    try:
        if args.mode == "scene":
            output_files = cutter.cut_by_scenes(
                video_path=args.video,
                output_dir=args.output,
                threshold=args.threshold
            )
        elif args.mode == "prompt":
            output_files = cutter.cut_by_prompt(
                video_path=args.video,
                prompt=args.prompt,
                output_dir=args.output,
                fps=args.fps,
                threshold=args.threshold
            )
        elif args.mode == "motion":
            output_files = cutter.cut_by_motion(
                video_path=args.video,
                output_dir=args.output,
                threshold=args.threshold
            )

        if output_files:
            logger.info("\n" + "="*50)
            logger.info(f"Successfully created {len(output_files)} clips!")
            logger.info(f"Output directory: {Path(args.output).absolute()}")
            logger.info("="*50)
        else:
            logger.warning("No clips were created.")

    except Exception as e:
        logger.error(f"Error processing video: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
