@echo off
set PYTHONUTF8=1
call "%~dp0config.bat"

lerobot-rollout ^
  --robot.type=so101_follower ^
  --robot.port=%FOLLOWER_PORT% ^
  --robot.id=%FOLLOWER_ID% ^
  --robot.num_read_retries=5 ^
  --robot.cameras="{ wrist: {type: opencv, index_or_path: %CAM_WRIST%, width: 640, height: 480, fps: %FPS%}, top: {type: opencv, index_or_path: %CAM_TOP%, width: 640, height: 480, fps: %FPS%} }" ^
  --policy.path=%POLICY_PATH% ^
  --device=cuda ^
  --fps=%FPS% ^
  --duration=60 ^
  --task="%TASK_DESC%" ^
  --policy.n_action_steps=25 ^
  --display_data=true
::  --rename_map="{\"observation.images.top\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}"
pause