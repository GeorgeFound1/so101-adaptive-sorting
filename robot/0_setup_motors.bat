@echo off
call "%~dp0config.bat"

echo 1 - Follower (%FOLLOWER_PORT%)
echo 2 - Leader (%LEADER_PORT%)
set /p choice="Viberi ruku (1 ili 2): "

if "%choice%"=="1" (
    lerobot-setup-motors --robot.type=so101_follower --robot.port=%FOLLOWER_PORT%
) else if "%choice%"=="2" (
    lerobot-setup-motors --teleop.type=so101_leader --teleop.port=%LEADER_PORT%
)
pause