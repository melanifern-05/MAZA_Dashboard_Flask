@echo off
cd /d "%~dp0"
title MAZA Intelligence - Flask
if not exist ".venv\Scripts\python.exe" (
  echo Creando entorno virtual para MAZA...
  py -m venv .venv
  if errorlevel 1 (echo No se encontro Python. Instala Python 3.11 o superior. & pause & exit /b 1)
)
echo Instalando dependencias del proyecto...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (echo No se pudieron instalar las dependencias. Revisa Internet y Python. & pause & exit /b 1)
echo.
echo Abre en tu navegador: http://127.0.0.1:5000
echo.
".venv\Scripts\python.exe" app.py
pause
