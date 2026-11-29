@echo off
call "%~dp0..\.venv\Scripts\activate.bat"
set FOLLOWER_PORT=COM6
set LEADER_PORT=COM5
set FOLLOWER_ID=so101_follower_main
set LEADER_ID=so101_leader_main
set CAM_WRIST=3
set CAM_TOP=2
set FPS=30  
set DATASET_NAME=so103_tea_bag
set TASK_DESC=Put the tea bag into the mug
set HF_ORG=local
set POLICY_PATH=ridemaur/TeamGeorge-act-step-20000