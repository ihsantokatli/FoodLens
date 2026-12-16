@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title FoodLens - FastAPI Servisi

echo ============================================================
echo   FoodLens  ^|  FastAPI Servisi (/predict + /explain)
echo ============================================================
echo.

REM ---------- 1) Python ----------
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY (
    py -3 --version >nul 2>&1
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY set "PY=python"

%PY% --version >nul 2>&1
if errorlevel 1 goto :python_yok
for /f "delims=" %%V in ('%PY% --version 2^>^&1') do set "PYVER=%%V"
echo [OK] Python: %PYVER%  ^(%PY%^)

REM ---------- 2) Paketler ----------
%PY% -c "import fastapi, uvicorn, torch, torchvision, PIL, multipart" >nul 2>&1
if errorlevel 1 goto :paket_yok
echo [OK] Paketler: fastapi + uvicorn + torch hazir

REM ---------- 3) Model ----------
set "MODEL="
for /f "delims=" %%D in ('dir /b /ad /o-n "runs" 2^>nul') do (
    if not defined MODEL if exist "runs\%%D\best.pt" set "MODEL=runs\%%D\best.pt"
)
if defined MODEL (
    echo [OK] Model: %MODEL%
) else (
    echo [UYARI] best.pt bulunamadi - servis mock modda acilir.
)

if /i "%~1"=="--kontrol" (
    echo.
    echo Kontrol tamam. ^(sunucu baslatilmadi^)
    exit /b 0
)

REM ---------- 4) Baslat ----------
echo.
echo Sunucu baslatiliyor... Swagger birkac saniye icinde acilacak.
echo Adres : http://127.0.0.1:8000
echo Docs  : http://127.0.0.1:8000/docs
echo Durdurmak icin: Ctrl+C veya bu pencereyi kapatin.
echo.
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 8; Start-Process 'http://127.0.0.1:8000/docs'"
%PY% -m uvicorn app.api:app --host 127.0.0.1 --port 8000
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [!] Sunucu hata ile kapandi ^(kod %RC%^).
    pause
)
exit /b %RC%

:python_yok
echo [HATA] Python bulunamadi.
echo        Python 3.9+ kurun: https://www.python.org/downloads/
echo.
pause
exit /b 1

:paket_yok
echo [HATA] Gerekli paketler eksik.
echo        Kurulum:  %PY% -m pip install -r requirements.txt
echo.
pause
exit /b 1
