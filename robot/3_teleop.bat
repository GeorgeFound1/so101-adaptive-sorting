@echo off
call "%~dp0config.bat"

lerobot-teleoperate ^
  --robot.type=so101_follower ^
  --robot.port=%FOLLOWER_PORT% ^
  --robot.id=%FOLLOWER_ID% ^
  --teleop.type=so101_leader ^
  --teleop.port=%LEADER_PORT% ^
  --teleop.id=%LEADER_ID% ^
  --fps=%FPS%
pause