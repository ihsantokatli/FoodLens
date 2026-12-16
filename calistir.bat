@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title FoodLens - Yemek Siniflandirma

echo ============================================================
echo   FoodLens  ^|  Yemek Siniflandirma (EfficientNet-B0)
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
%PY% -c "import gradio, torch, torchvision, PIL" >nul 2>&1
if errorlevel 1 goto :paket_yok
echo [OK] Paketler: gradio + torch + torchvision hazir

REM ---------- 3) Model ----------
set "MODEL="
for /f "delims=" %%D in ('dir /b /ad /o-n "runs" 2^>nul') do (
    if not defined MODEL if exist "runs\%%D\best.pt" set "MODEL=runs\%%D\best.pt"
)
if defined MODEL (
    echo [OK] Model: %MODEL%
) else (
    echo [UYARI] best.pt bulunamadi - arayuz acilir ama tahmin yapamaz.
    echo         Cozum: runs/[tarih]_[ad]/best.pt koyun veya FOODLENS_CHECKPOINT ayarlayin.
)

if /i "%~1"=="--kontrol" (
    echo.
    echo Kontrol tamam. ^(uygulama baslatilmadi^)
    exit /b 0
)

REM ---------- 4) Baslat ----------
echo.
echo Arayuz baslatiliyor... Tarayici birkac saniye icinde acilacak.
echo Adres: http://127.0.0.1:7860
echo Durdurmak icin: Ctrl+C veya bu pencereyi kapatin.
echo.
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 8; Start-Process 'http://127.0.0.1:7860'"
%PY% app\gradio_app.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [!] Uygulama hata ile kapandi ^(kod %RC%^).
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
