@echo off
cd /d "%~dp0"
if exist "%LOCALAPPDATA%\Programs\Python\Python315\pythonw.exe" (
    start "" "%LOCALAPPDATA%\Programs\Python\Python315\pythonw.exe" "%~dp0soma_app.py"
) else (
    start "" pyw "%~dp0soma_app.py"
)
exit /b 0
