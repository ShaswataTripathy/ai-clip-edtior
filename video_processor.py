"""
AI Video Clip Cutter - Main Video Processing Module
Uses LLaVA 7B with 4-bit quantization for local, offline video analysis
"""

import os
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class VideoSegment:
    """Represents a video segment with start/end timestamps"""
    start_time: float
    end_time: float
    score: float
    description: str


class LLaVAVideoAnalyzer:
    """Analyzes video frames using quantized LLaVA model"""

    def __init__(self, model_name: str = "llava-hf/llava-1.5-7b-hf", quantize: bool = True, offline: bool = False):
        """
        Initialize LLaVA model with quantization

        Args:
            model_name: HuggingFace model identifier
            quantize: Whether to use 4-bit quantization (recommended for 8GB VRAM)
            offline: If True, only use cached models (no internet access)
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing LLaVA on device: {self.device}")

        # Set local_files_only for offline mode
        local_files_only = offline

        # CRITICAL: Set HF_HUB_OFFLINE to prevent ANY network requests
        if offline:
            os.environ['HF_HUB_OFFLINE'] = '1'

        # Get cache directory from environment if set
        cache_dir = os.environ.get('TRANSFORMERS_CACHE', None)

        logger.info(f"Loading from cache: {cache_dir if cache_dir else 'default location'}")
        logger.info(f"Offline mode: {offline}")

        if quantize and self.device == "cuda":
            logger.info("Loading model with 4-bit quantization...")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )

            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map="auto",
                dtype=torch.float16,
                low_cpu_mem_usage=True,
                cache_dir=cache_dir,
                local_files_only=local_files_only
            )
        else:
            logger.info("Loading model without quantization...")
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_name,
                dtype=torch.float16,
                device_map="auto",
                cache_dir=cache_dir,
                local_files_only=local_files_only
            )

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only
        )
        logger.info("Model loaded successfully!")

    def analyze_frame(self, frame: np.ndarray, prompt: str) -> Tuple[str, float]:
        """
        Analyze a single frame with the given prompt

        Args:
            frame: Frame as numpy array (BGR format from OpenCV)
            prompt: User prompt to analyze the frame

        Returns:
            Tuple of (response text, confidence score)
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        # Prepare prompt for LLaVA
        full_prompt = f"USER: <image>\n{prompt}\nASSISTANT:"

        inputs = self.processor(
            text=full_prompt,
            images=image,
            return_tensors="pt"
        ).to(self.device)

        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                temperature=0.0
            )

        response = self.processor.decode(outputs[0], skip_special_tokens=True)

        # Extract just the assistant's response
        if "ASSISTANT:" in response:
            response = response.split("ASSISTANT:")[-1].strip()

        # Simple confidence scoring based on response
        confidence = self._calculate_confidence(response, prompt)

        return response, confidence

    def _calculate_confidence(self, response: str, prompt: str) -> float:
        """
        Calculate confidence score based on response

        Args:
            response: Model's response
            prompt: Original prompt

        Returns:
            Confidence score between 0 and 1
        """
        response_lower = response.lower()

        # Check for positive indicators
        positive_words = ["yes", "contains", "shows", "displays", "includes", "visible", "present"]
        negative_words = ["no", "not", "doesn't", "don't", "absent", "missing", "without"]

        positive_score = sum(1 for word in positive_words if word in response_lower)
        negative_score = sum(1 for word in negative_words if word in response_lower)

        if positive_score > negative_score:
            return min(0.5 + (positive_score * 0.15), 1.0)
        else:
            return max(0.3 - (negative_score * 0.1), 0.0)


class VideoProcessor:
    """Main video processing class for extracting and cutting clips"""

    def __init__(self, analyzer: LLaVAVideoAnalyzer):
        """
        Initialize video processor

        Args:
            analyzer: LLaVAVideoAnalyzer instance
        """
        self.analyzer = analyzer

    def extract_frames(
        self,
        video_path: str,
        fps: Optional[float] = None,
        max_frames: Optional[int] = None
    ) -> List[Tuple[float, np.ndarray]]:
        """
        Extract frames from video

        Args:
            video_path: Path to video file
            fps: Frames per second to extract (None = all frames)
            max_frames: Maximum number of frames to extract

        Returns:
            List of (timestamp, frame) tuples
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Video: {video_fps} FPS, {total_frames} total frames")

        frames = []
        frame_idx = 0

        # Calculate frame skip if fps is specified
        frame_skip = int(video_fps / fps) if fps else 1

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                timestamp = frame_idx / video_fps
                frames.append((timestamp, frame))

                if max_frames and len(frames) >= max_frames:
                    break

            frame_idx += 1

        cap.release()
        logger.info(f"Extracted {len(frames)} frames")

        return frames

    def analyze_video(
        self,
        video_path: str,
        prompt: str,
        fps: float = 1.0,
        threshold: float = 0.5
    ) -> List[VideoSegment]:
        """
        Analyze video and find segments matching the prompt

        Args:
            video_path: Path to video file
            prompt: User prompt describing what to look for
            fps: Frames per second to analyze
            threshold: Confidence threshold for matching frames

        Returns:
            List of VideoSegment objects
        """
        logger.info(f"Analyzing video: {video_path}")
        logger.info(f"Prompt: {prompt}")

        frames = self.extract_frames(video_path, fps=fps)
        segments = []

        current_segment_start = None
        current_segment_scores = []

        for timestamp, frame in frames:
            logger.info(f"Analyzing frame at {timestamp:.2f}s...")
            response, confidence = self.analyzer.analyze_frame(frame, prompt)

            logger.info(f"  Response: {response[:100]}... (confidence: {confidence:.2f})")

            if confidence >= threshold:
                if current_segment_start is None:
                    current_segment_start = timestamp
                current_segment_scores.append(confidence)
            else:
                if current_segment_start is not None:
                    # End current segment
                    avg_score = np.mean(current_segment_scores)
                    segment = VideoSegment(
                        start_time=current_segment_start,
                        end_time=timestamp,
                        score=avg_score,
                        description=response
                    )
                    segments.append(segment)

                    current_segment_start = None
                    current_segment_scores = []

        # Handle final segment
        if current_segment_start is not None:
            avg_score = np.mean(current_segment_scores)
            segment = VideoSegment(
                start_time=current_segment_start,
                end_time=frames[-1][0],
                score=avg_score,
                description="Final segment"
            )
            segments.append(segment)

        logger.info(f"Found {len(segments)} segments")
        return segments

    def cut_video(
        self,
        input_video: str,
        segments: List[VideoSegment],
        output_dir: str = "output"
    ) -> List[str]:
        """
        Cut video into segments using FFmpeg

        Args:
            input_video: Path to input video
            segments: List of VideoSegment objects
            output_dir: Directory to save output clips

        Returns:
            List of output file paths
        """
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
