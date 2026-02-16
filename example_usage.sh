#!/bin/bash
# Example usage scripts for AI Clip Cutter

echo "AI Clip Cutter - Example Usage"
echo "================================"
echo ""

# Check if video file is provided
if [ $# -eq 0 ]; then
    echo "Usage: ./example_usage.sh <path_to_video.mp4>"
    echo ""
    echo "Example: ./example_usage.sh myvideo.mp4"
    exit 1
fi

VIDEO_FILE="$1"

if [ ! -f "$VIDEO_FILE" ]; then
    echo "Error: Video file not found: $VIDEO_FILE"
    exit 1
fi

echo "Using video: $VIDEO_FILE"
echo ""

# Example 1: Scene detection
echo "Example 1: Cut at scene changes (whenever frame changes)"
echo "---------------------------------------------------------"
echo "Command: python clip_cutter.py --video \"$VIDEO_FILE\" --mode scene"
echo ""
read -p "Run this example? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python clip_cutter.py --video "$VIDEO_FILE" --mode scene
    echo ""
fi

# Example 2: Motion detection
echo "Example 2: Cut segments with motion"
echo "------------------------------------"
echo "Command: python clip_cutter.py --video \"$VIDEO_FILE\" --mode motion"
echo ""
read -p "Run this example? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python clip_cutter.py --video "$VIDEO_FILE" --mode motion
    echo ""
fi

# Example 3: AI prompt - find people
echo "Example 3: AI content analysis - find frames with people"
echo "---------------------------------------------------------"
echo "Command: python clip_cutter.py --video \"$VIDEO_FILE\" --mode prompt --prompt \"Are there people in this frame?\""
echo ""
read -p "Run this example? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python clip_cutter.py --video "$VIDEO_FILE" --mode prompt --prompt "Are there people in this frame?"
    echo ""
fi

echo "Done! Check the 'output' directory for clips."
