@echo off
rem 由项目根目录调用。GPU 环境须实际可用，离线或驱动不可用时仍可用 CPU。
set "ZL_PY=.venv\Scripts\python.exe"
if not exist ".venv-gpu\Scripts\python.exe" exit /b 0
".venv-gpu\Scripts\python.exe" -c "import torch,torchvision,flask,ultralytics,cv2;assert torch.cuda.is_available()" >nul 2>&1
if not errorlevel 1 set "ZL_PY=.venv-gpu\Scripts\python.exe"
exit /b 0
