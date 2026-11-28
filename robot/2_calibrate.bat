@echo off
call "%~dp0config.bat"

echo === KALIBROVKA FOLLOWER (COM4) ===
lerobot-calibrate --robot.type=so101_follower --robot.port=%FOLLOWER_PORT% --robot.id=%FOLLOWER_ID%

echo.
echo === KALIBROVKA LEADER (COM3) ===
lerobot-calibrate --teleop.type=so101_leader --teleop.port=%LEADER_PORT% --teleop.id=%LEADER_ID%
pause