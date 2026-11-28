@echo off
call "%~dp0..\.venv\Scripts\activate.bat"

:: === ПОРТЫ (узнаешь через 1_find_ports.bat) ===
set FOLLOWER_PORT=COM6
set LEADER_PORT=COM5

:: === ID РУК (для сохранения файлов калибровки) ===
set FOLLOWER_ID=so101_follower_main
set LEADER_ID=so101_leader_main

:: === КАМЕРЫ (индексы узнаешь через 1_find_ports.bat) ===
set CAM_WRIST=2
set CAM_TOP=3
set FPS=30  
:: === HUGGING FACE (уточни у ML-щика #1) ===
set DATASET_NAME=so102_tea_bag
set POLICY_PATH=%HF_ORG%/smolvla_tea_bag
set TASK_DESC=Put the tea bag into the mug
set HF_ORG=local