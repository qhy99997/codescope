@echo off
setlocal
set "PLUGIN_ROOT=%~dp0.."
cd /d "%PLUGIN_ROOT%"
set "CODESCOPE_PLUGIN_ROOT=%PLUGIN_ROOT%"
set "CODESCOPE_DATA_DIR=%PLUGIN_ROOT%\data"
"%PLUGIN_ROOT%\.venv\Scripts\python.exe" -m codescope.web_dashboard --data-dir "%PLUGIN_ROOT%\data" --open %*
endlocal
