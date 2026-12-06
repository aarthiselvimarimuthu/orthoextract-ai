@echo off
REM Lets you type "orthoextract ..." (or ".\orthoextract ...") in this folder without activating .venv
"%~dp0.venv\Scripts\python.exe" -m orthoextract %*
