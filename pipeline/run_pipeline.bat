@echo off
rem Double-click to run the whole show analysis pipeline in this window.
cd /d "%~dp0"
"C:\whisper-env\Scripts\python.exe" run_pipeline.py
