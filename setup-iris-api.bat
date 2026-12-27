@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title FastSD CPU - Iris-3B API

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=up"

if not defined IRIS_MODEL_ID set "IRIS_MODEL_ID=rupeshs/iris-3b-int8-ov"
if not defined IRIS_API_PORT set "IRIS_API_PORT=8000"
if not defined IRIS_STEPS set "IRIS_STEPS=4"
if not defined IRIS_LOW_MEMORY set "IRIS_LOW_MEMORY=1"
if not defined DEVICE set "DEVICE=CPU"
set "UV_EXE="

if /I "%ACTION%"=="install" goto install_only
if /I "%ACTION%"=="up" goto start
if /I "%ACTION%"=="start" goto start
if /I "%ACTION%"=="docker" goto docker_up
if /I "%ACTION%"=="down" goto docker_down
if /I "%ACTION%"=="logs" goto docker_logs
if /I "%ACTION%"=="help" goto usage
if /I "%ACTION%"=="-h" goto usage
if /I "%ACTION%"=="--help" goto usage

:usage
echo Usage: setup-iris-api.bat [up^|install^|docker^|down^|logs]
echo.
echo   up       Install dependencies if needed and start the API (default)
echo   install  Only install the Python environment and dependencies
echo   docker   Start the API with Docker Compose instead of the local env
echo   down     Stop the Docker Compose API
echo   logs     Follow the Docker Compose logs
echo.
echo Environment variables:
echo   IRIS_MODEL_ID          Default: rupeshs/iris-3b-int8-ov
echo   IRIS_API_PORT          Default: 8000
echo   IRIS_STEPS             Default: 4
echo   IRIS_WARMUP            Default: 1 (set 0 to skip startup generation)
echo   IRIS_LOW_MEMORY        Default: 1 (keep one Iris model in RAM at a time)
echo   API_KEY                Optional bearer token for API clients
echo   HF_TOKEN               Optional Hugging Face token
goto finish

:install_only
call :ensure_env
if errorlevel 1 goto failed
echo Setup complete. Start the API with setup-iris-api.bat
goto finish

:start
call :ensure_env
if errorlevel 1 goto failed
set "PATH=%PATH%;%~dp0env\Lib\site-packages\openvino\libs"

echo.
echo Local docs:   http://localhost:%IRIS_API_PORT%/docs
echo Network docs: the exact URL is printed below, for example
echo               http://^<this-computer-ip^>:%IRIS_API_PORT%/docs
echo Model:        %IRIS_MODEL_ID%
echo Image size:   1024x1024
echo This model needs about 8.4 GB of RAM.
echo.
echo If other devices cannot connect, allow Python through Windows Firewall.
echo Press Ctrl+C to stop the API.
echo.
"%UV_EXE%" run --no-project --python "%PYTHON%" "%~dp0src\app.py" --iris-api --iris_model_id "%IRIS_MODEL_ID%" --port %IRIS_API_PORT%
echo.
echo The API stopped.
goto finish

:docker_up
call :ensure_docker
if errorlevel 1 goto failed
call :ensure_docker_env
echo Building and starting the Iris-3B API. The first run downloads the model.
docker compose -f docker-compose.iris-api.yml --env-file .env.iris up --build -d
if errorlevel 1 goto failed
echo.
echo Local docs:   http://localhost:%IRIS_API_PORT%/docs
echo Network docs: use this computer's IP with port %IRIS_API_PORT%
echo Follow logs:  setup-iris-api.bat logs
echo Stop:         setup-iris-api.bat down
goto finish

:docker_down
call :ensure_docker
if errorlevel 1 goto failed
call :ensure_docker_env
docker compose -f docker-compose.iris-api.yml --env-file .env.iris down
goto finish

:docker_logs
call :ensure_docker
if errorlevel 1 goto failed
call :ensure_docker_env
docker compose -f docker-compose.iris-api.yml --env-file .env.iris logs -f iris-api
goto finish

:ensure_env
call :ensure_uv
if errorlevel 1 exit /b 1

set "PYTHON=%~dp0env\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Creating Python 3.11 environment in env ...
    "%UV_EXE%" venv --python 3.11.6 "%~dp0env"
    if errorlevel 1 exit /b 1
)

"%PYTHON%" -c "import torch, diffusers, transformers, fastapi, uvicorn, PIL, openvino, yaml" >nul 2>&1
if not errorlevel 1 exit /b 0

echo Installing dependencies. The first run can take several minutes...
"%UV_EXE%" pip install --python "%PYTHON%" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
"%UV_EXE%" pip install --python "%PYTHON%" -r "%~dp0requirements.txt"
exit /b %errorlevel%

:ensure_uv
if not defined UV_EXE for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%i"
if defined UV_EXE exit /b 0
echo uv was not found. Installing uv...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%i"
if not defined UV_EXE (
    echo Error: could not install uv automatically.
    echo Install it from https://docs.astral.sh/uv/getting-started/installation/ and run this again.
    exit /b 1
)
exit /b 0

:ensure_docker
where docker >nul 2>&1
if errorlevel 1 (
    echo Docker was not found. Install Docker or run setup-iris-api.bat without "docker".
    exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
    echo Docker is installed but the engine is not running.
    exit /b 1
)
docker compose version >nul 2>&1
if errorlevel 1 (
    echo Docker Compose v2 is required.
    exit /b 1
)
exit /b 0

:ensure_docker_env
if exist ".env.iris" exit /b 0
echo Creating .env.iris
> ".env.iris" echo # Iris-3B OpenAI-compatible image API
>> ".env.iris" echo IRIS_MODEL_ID=%IRIS_MODEL_ID%
>> ".env.iris" echo IRIS_API_PORT=%IRIS_API_PORT%
>> ".env.iris" echo IRIS_STEPS=%IRIS_STEPS%
>> ".env.iris" echo IRIS_WARMUP=1
>> ".env.iris" echo IRIS_LOW_MEMORY=%IRIS_LOW_MEMORY%
>> ".env.iris" echo DEVICE=%DEVICE%
>> ".env.iris" echo API_KEY=%API_KEY%
>> ".env.iris" echo HF_TOKEN=%HF_TOKEN%
exit /b 0

:failed
echo.
pause
exit /b 1

:finish
echo.
pause
exit /b 0
