@echo off
set PYTHONUTF8=1
call "%~dp0config.bat"

lerobot-record ^
  --robot.type=so101_follower ^
  --robot.port=%FOLLOWER_PORT% ^
  --robot.id=%FOLLOWER_ID% ^
  --robot.num_read_retries=5 ^
  --robot.cameras="{ wrist: {type: opencv, index_or_path: %CAM_WRIST%, width: 640, height: 480, fps: %FPS%}, top: {type: opencv, index_or_path: %CAM_TOP%, width: 640, height: 480, fps: %FPS%} }" ^
  --teleop.type=so101_leader ^
  --teleop.port=%LEADER_PORT% ^
  --teleop.id=%LEADER_ID% ^
  --display_data=true ^
  --dataset.repo_id=%HF_ORG%/%DATASET_NAME% ^
  --dataset.root=C:\lerobot_data\%DATASET_NAME% ^
  --dataset.num_episodes=20 ^
  --dataset.episode_time_s=20 ^
  --dataset.reset_time_s=5 ^
  --dataset.streaming_encoding=true ^
  --dataset.encoder_threads=2 ^
  --dataset.single_task="%TASK_DESC%" ^
  --dataset.fps=%FPS% ^
  --dataset.push_to_hub=false
pause