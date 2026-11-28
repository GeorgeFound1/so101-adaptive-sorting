@echo off
call "%~dp0config.bat"

echo === POISK COM-PORTOV ===
lerobot-find-port

echo.
echo === POISK KAMER (OpenCV) ===
python -c "import cv2; print('Available cameras:', [i for i in range(6) if cv2.VideoCapture(i, cv2.CAP_DSHOW).isOpened()])"
pause