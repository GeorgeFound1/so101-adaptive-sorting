@echo off
call "%~dp0..\.venv\Scripts\activate.bat"
set FOLLOWER_PORT=COM6
set LEADER_PORT=COM7
set FOLLOWER_ID=so101_follower_main
set LEADER_ID=so101_leader_main
set CAM_WRIST=2
set CAM_TOP=1
set FPS=30  
set DATASET_NAME=so103_tea_bag
set TASK_DESC=Put the tea bag into the mug
set HF_ORG=local
set POLICY_PATH=ridemaur/TeamGeorge-act-extra-total30000
::set POLICY_PATH=ridemaur/TeamGeorge-smolvla-extra-total17000