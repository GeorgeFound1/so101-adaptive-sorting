@echo off
call "%~dp0config.bat"

lerobot-record ^
  --robot.type=so101_follower ^
  --robot.port=%FOLLOWER_PORT% ^
  --robot.id=%FOLLOWER_ID% ^
  --robot.cameras="{ wrist: {type: opencv, index_or_path: %CAM_WRIST%, width: 640, height: 480, fps: %FPS%}, top: {type: opencv, index_or_path: %CAM_TOP%, width: 640, height: 480, fps: %FPS%} }" ^
  --display_data=true ^
  --dataset.repo_id=%HF_ORG%/eval_%DATASET_NAME% ^
  --dataset.num_episodes=10 ^
  --dataset.single_task="%TASK_DESC%" ^
  --policy.path=%POLICY_PATH%
pause