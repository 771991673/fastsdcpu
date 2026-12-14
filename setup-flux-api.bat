@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title FastSD FLUX.2-klein API

echo FastSD CPU - FLUX.2-klein OpenAI image API
echo.

if /I "%~1"=="down" goto docker_down
if /I "%~1"=="logs" goto docker_logs

set "USE_DOCKER=0"
if /I "%~1"=="local" goto start_local
where docker >nul 2>&1
if errorlevel 1 goto start_local
docker info >nul 2>&1
if errorlevel 1 goto start_local
docker compose version >nul 2>&1
if errorlevel 1 goto start_local
set "USE_DOCKER=1"

echo Building and starting the FLUX.2-klein API in Docker.
echo The first run downloads the model. This model needs about 8 GB of RAM.
call :ensure_env
docker compose -f docker-compose.flux-api.yml --env-file .env.flux up --build -d
if errorlevel 1 goto failed
echo.
echo API:  http://localhost:8000
echo Docs: http://localhost:8000/docs
echo The first start can take several minutes while the model downloads.
echo.
echo Follow logs: setup-flux-api.bat logs
echo Stop:         setup-flux-api.bat down
goto finish

:start_local
echo Docker is not available, so the API will start with the local Python environment.
echo.

set "PYTHON_COMMAND=%~dp0env\Scripts\python.exe"
if not exist "%PYTHON_COMMAND%" goto no_python
where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: uv command not found, please install uv and try again.
    goto failed
)

powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/docs -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if not errorlevel 1 (
    echo The API is already running.
    start "" http://localhost:8000/docs
    goto finish
)

set "PATH=%PATH%;%~dp0env\Lib\site-packages\openvino\libs"
set "DEVICE=CPU"
set "FLUX_WARMUP=0"
set "FLUX_STEPS=4"
set "FLUX_MODEL_ID=rupeshs/flux2-klein-4b-int4-ov"

echo Starting http://localhost:8000
echo Leave this window open. Docs will open when the server is ready.
echo The FLUX model downloads on the first image request.
echo.

start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 90; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/docs -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://localhost:8000/docs'; exit 0 } } catch { Start-Sleep -Seconds 2 } }"

uv run --no-project --python "%PYTHON_COMMAND%" "%~dp0src\app.py" --openai-api --port 8000
echo.
echo The API stopped.
goto finish

:no_python
echo Python was not found at env\Scripts\python.exe
echo Run install.bat first, then double-click setup-flux-api.bat again.
goto failed

:docker_down
where docker >nul 2>&1
if errorlevel 1 goto no_docker_cmd
call :ensure_env
docker compose -f docker-compose.flux-api.yml --env-file .env.flux down
goto finish

:docker_logs
where docker >nul 2>&1
if errorlevel 1 goto no_docker_cmd
call :ensure_env
docker compose -f docker-compose.flux-api.yml --env-file .env.flux logs -f flux-api
goto finish

:no_docker_cmd
echo Docker is not installed, so there is no container to control.
echo Double-click setup-flux-api.bat to start the local API.
goto failed

:ensure_env
if exist ".env.flux" exit /b 0
echo Creating .env.flux
> ".env.flux" echo DEVICE=CPU
>> ".env.flux" echo FLUX_API_PORT=8000
>> ".env.flux" echo FLUX_STEPS=4
>> ".env.flux" echo FLUX_WARMUP=1
>> ".env.flux" echo FLUX_MODEL_ID=rupeshs/flux2-klein-4b-int4-ov
>> ".env.flux" echo API_KEY=
>> ".env.flux" echo HF_TOKEN=
exit /b 0

:failed
echo.
pause
exit /b 1

:finish
echo.
pause
exit /b 0
