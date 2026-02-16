@echo off
REM Example usage scripts for AI Clip Cutter (Windows)

echo AI Clip Cutter - Example Usage
echo ================================
echo.

if "%~1"=="" (
    echo Usage: example_usage.bat path_to_video.mp4
    echo.
    echo Example: example_usage.bat myvideo.mp4
    exit /b 1
)

set VIDEO_FILE=%~1

if not exist "%VIDEO_FILE%" (
    echo Error: Video file not found: %VIDEO_FILE%
    exit /b 1
)

echo Using video: %VIDEO_FILE%
echo.

REM Example 1: Scene detection
echo Example 1: Cut at scene changes (whenever frame changes)
echo ---------------------------------------------------------
echo Command: python clip_cutter.py --video "%VIDEO_FILE%" --mode scene
echo.
set /p RUN="Run this example? (y/n) "
if /i "%RUN%"=="y" (
    python clip_cutter.py --video "%VIDEO_FILE%" --mode scene
    echo.
)

REM Example 2: Motion detection
echo Example 2: Cut segments with motion
echo ------------------------------------
echo Command: python clip_cutter.py --video "%VIDEO_FILE%" --mode motion
echo.
set /p RUN="Run this example? (y/n) "
if /i "%RUN%"=="y" (
    python clip_cutter.py --video "%VIDEO_FILE%" --mode motion
    echo.
)

REM Example 3: AI prompt
echo Example 3: AI content analysis - find frames with people
echo ---------------------------------------------------------
echo Command: python clip_cutter.py --video "%VIDEO_FILE%" --mode prompt --prompt "Are there people in this frame?"
echo.
set /p RUN="Run this example? (y/n) "
if /i "%RUN%"=="y" (
    python clip_cutter.py --video "%VIDEO_FILE%" --mode prompt --prompt "Are there people in this frame?"
    echo.
)

echo Done! Check the 'output' directory for clips.
pause
