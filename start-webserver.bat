@echo off
setlocal
echo Starting fastsdcpu...

set "PYTHON_COMMAND=%~dp0env\Scripts\python.exe"
if not exist "%PYTHON_COMMAND%" (
    echo "Error: Python environment not found, please run install.bat first"
    pause
    exit /b 1
)

where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo "Error: uv command not found, please install uv and try again"
    pause
    exit /b 1
)

for /f "tokens=2" %%I in ('"%PYTHON_COMMAND%" --version 2^>^&1') do (
    set "python_version=%%I"
)

echo Python version: %python_version%

set PATH=%PATH%;%~dp0env\Lib\site-packages\openvino\libs
uv run --no-project --python "%PYTHON_COMMAND%" "%~dp0\src\app.py" --api