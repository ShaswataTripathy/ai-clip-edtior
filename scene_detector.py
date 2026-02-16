"""
Scene Detection Module
Detects scene changes in videos for automatic segmentation
"""

import cv2
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
import logging
from scenedetect import detect, ContentDetector, AdaptiveDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SceneChange:
    """Represents a scene change detection"""
    frame_num: int
    timestamp: float
    score: float


class SceneDetector:
    """Detects scene changes in videos"""

    def __init__(self, method: str = "content", threshold: float = 27.0):
        """
        Initialize scene detector

        Args:
            method: Detection method ("content" or "adaptive")
            threshold: Detection threshold (lower = more sensitive)
        """
        self.method = method
        self.threshold = threshold

    def detect_scenes(self, video_path: str) -> List[Tuple[float, float]]:
        """
        Detect scenes in video using PySceneDetect

        Args:
            video_path: Path to video file

        Returns:
            List of (start_time, end_time) tuples for each scene
        """
        logger.info(f"Detecting scenes in: {video_path}")

        if self.method == "content":
            detector = ContentDetector(threshold=self.threshold)
        else:
            detector = AdaptiveDetector()

        scene_list = detect(video_path, detector)

        logger.info(f"Detected {len(scene_list)} scenes")

        # Convert to timestamps
        scenes = []
        for scene in scene_list:
            start_time = scene[0].get_seconds()
            end_time = scene[1].get_seconds()
            scenes.append((start_time, end_time))
            logger.info(f"  Scene: {start_time:.2f}s - {end_time:.2f}s")

        return scenes

    def detect_frame_changes_manual(
        self,
        video_path: str,
        threshold: float = 30.0,
        min_scene_duration: float = 1.0
    ) -> List[Tuple[float, float]]:
        """
        Manually detect frame changes using histogram comparison
        More control than PySceneDetect for specific use cases

        Args:
            video_path: Path to video file
            threshold: Difference threshold (0-100, lower = more sensitive)
            min_scene_duration: Minimum scene duration in seconds

        Returns:
            List of (start_time, end_time) tuples for each scene
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        min_frames = int(min_scene_duration * fps)

        logger.info(f"Analyzing {total_frames} frames at {fps} FPS")

        prev_frame = None
        scene_changes = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if prev_frame is not None:
                # Calculate histogram difference
                diff = self._calculate_frame_difference(prev_frame, frame)

                if diff > threshold:
                    timestamp = frame_idx / fps
                    scene_changes.append(SceneChange(frame_idx, timestamp, diff))
                    logger.info(f"Scene change at {timestamp:.2f}s (score: {diff:.2f})")

            prev_frame = frame
            frame_idx += 1

        cap.release()

        # Convert scene changes to segments
        scenes = self._changes_to_segments(scene_changes, total_frames, fps, min_frames)

        logger.info(f"Found {len(scenes)} scenes after filtering")
        return scenes

    def _calculate_frame_difference(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        Calculate difference between two frames using histogram comparison

        Args:
            frame1: First frame
            frame2: Second frame

        Returns:
            Difference score (0-100)
        """
        # Convert to HSV for better comparison
        hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)

        # Calculate histograms
        hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])

        # Normalize histograms
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)

        # Compare using Chi-Square
        diff = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQR)

        # Normalize to 0-100 range (roughly)
        return min(diff * 10, 100)

    def _changes_to_segments(
        self,
        changes: List[SceneChange],
        total_frames: int,
        fps: float,
        min_frames: int
    ) -> List[Tuple[float, float]]:
        """
        Convert scene changes to segments with minimum duration filtering

        Args:
            changes: List of SceneChange objects
            total_frames: Total frames in video
            fps: Video frame rate
            min_frames: Minimum frames per scene

        Returns:
            List of (start_time, end_time) tuples
        """
        if not changes:
            # No scene changes detected, return entire video as one scene
            return [(0.0, total_frames / fps)]

        segments = []
        start_frame = 0

        for change in changes:
            if change.frame_num - start_frame >= min_frames:
                start_time = start_frame / fps
                end_time = change.frame_num / fps
                segments.append((start_time, end_time))
                start_frame = change.frame_num

        # Add final segment
        if total_frames - start_frame >= min_frames:
            start_time = start_frame / fps
            end_time = total_frames / fps
            segments.append((start_time, end_time))

        return segments


class MotionDetector:
    """Detects motion/activity in video frames"""

    def __init__(self, threshold: float = 5000):
        """
        Initialize motion detector

        Args:
            threshold: Motion detection threshold
        """
        self.threshold = threshold
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=16,
            detectShadows=True
        )

    def detect_motion_segments(
        self,
        video_path: str,
        min_motion_duration: float = 2.0
    ) -> List[Tuple[float, float]]:
        """
        Detect segments with significant motion

        Args:
            video_path: Path to video file
            min_motion_duration: Minimum duration of motion in seconds

        Returns:
            List of (start_time, end_time) tuples with motion
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        min_frames = int(min_motion_duration * fps)

        logger.info(f"Detecting motion in video...")

        motion_frames = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Apply background subtraction
            fg_mask = self.background_subtractor.apply(frame)

            # Calculate motion amount
            motion_pixels = cv2.countNonZero(fg_mask)

            if motion_pixels > self.threshold:
                timestamp = frame_idx / fps
                motion_frames.append((frame_idx, timestamp))

            frame_idx += 1

        cap.release()

        # Convert motion frames to segments
        segments = self._frames_to_segments(motion_frames, min_frames, fps)

        logger.info(f"Found {len(segments)} motion segments")
        return segments

    def _frames_to_segments(
        self,
        frames: List[Tuple[int, float]],
        min_frames: int,
        fps: float
    ) -> List[Tuple[float, float]]:
        """
        Convert motion frames to continuous segments

        Args:
            frames: List of (frame_num, timestamp) tuples with motion
            min_frames: Minimum frames per segment
            fps: Video frame rate

        Returns:
            List of (start_time, end_time) tuples
        """
        if not frames:
            return []

        segments = []
        segment_start = frames[0][1]
        prev_frame_num = frames[0][0]

        for frame_num, timestamp in frames[1:]:
            # Check if there's a gap
            if frame_num - prev_frame_num > fps:  # Gap of more than 1 second
                # End current segment
                if (prev_frame_num - frames[0][0]) >= min_frames:
                    segments.append((segment_start, timestamp))
                segment_start = timestamp

            prev_frame_num = frame_num

        # Add final segment
        if len(frames) > 0:
            segments.append((segment_start, frames[-1][1]))

        return segments
