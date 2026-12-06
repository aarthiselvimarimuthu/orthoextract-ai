@echo off
REM ==== OrthoExtract question/answer mode in the console - double-click to start ====
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First start: installing OrthoExtract into .venv ...
  call install.bat || (echo Installation failed - see messages above. & pause & exit /b 1)
)
".venv\Scripts\python.exe" -m orthoextract interactive
pause
