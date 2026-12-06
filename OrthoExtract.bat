@echo off
REM ==== OrthoExtract desktop app - double-click to start ====
REM No need to activate anything: this uses the project's own Python in .venv
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First start: installing OrthoExtract into .venv ...
  call install.bat || (echo Installation failed - see messages above. & pause & exit /b 1)
)
echo Starting OrthoExtract ... (keep this window open; errors are shown here)
".venv\Scripts\python.exe" -m orthoextract gui
if errorlevel 1 pause
