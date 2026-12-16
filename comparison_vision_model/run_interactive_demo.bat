@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================================
echo  Feichu Filming Robot - C++17 NanoTrack V2 Manual-Target Auto-Tracker
echo  Controls:
echo    1. Drag mouse on first frame to select target box, press ENTER / SPACE
echo    2. During tracking: Drag mouse anytime OR press [R] to re-select target
echo    3. Press [B] to hot-swap C++ backend: opencv / explicit / vittrack
echo    4. Press [Q] or [ESC] to quit
echo ============================================================================
if "%~1"=="" (
    if exist "results\sample_lux_720p.avi" (
        echo Opening bundled LUX soap-box 720p video...
        nanotrack_v2_tracker.exe --video "results\sample_lux_720p.avi" --backend opencv
    ) else (
        echo Opening live camera 0...
        nanotrack_v2_tracker.exe --camera 0 --backend opencv
    )
) else (
    nanotrack_v2_tracker.exe --video "%~1" --backend opencv
)
pause
