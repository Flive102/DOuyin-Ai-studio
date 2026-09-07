@echo off
chcp 65001 >nul
title Douyin AI Video Processing Pipeline
echo ========================================================
echo   DOUYIN AI STUDIO - MASTER RUNNER (WINDOWS)
echo ========================================================

cd /d "%~dp0"

rem Kiem tra moi truong Python
if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Kich hoat moi truong ao .venv...
    call .venv\Scripts\activate.bat
) else if exist "ai_env\Scripts\activate.bat" (
    echo [INFO] Kich hoat moi truong ao ai_env...
    call ai_env\Scripts\activate.bat
)

rem Chay master_run.py
python master_run.py
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Pipeline ket thuc voi ma loi: %ERRORLEVEL%
) else (
    echo [SUCCESS] Pipeline hoan tat xuat sac!
)

pause

