@echo off
call "%~dp0config.bat"

echo === KALIBROVKA FOLLOWER (%FOLLOWER_PORT%) ===
lerobot-calibrate --robot.type=so101_follower --robot.port=%FOLLOWER_PORT% --robot.id=%FOLLOWER_ID%

echo.
echo === KALIBROVKA LEADER (%LEADER_PORT%) ===
lerobot-calibrate --teleop.type=so101_leader --teleop.port=%LEADER_PORT% --teleop.id=%LEADER_ID%
pause