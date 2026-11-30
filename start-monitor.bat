@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto :location_error

if not exist "app.py" goto :missing_project
if not exist "pyproject.toml" goto :missing_project
if not exist "uv.lock" goto :missing_project

where /q uv.exe
if errorlevel 1 goto :missing_uv

echo Starting the monitoring tool. Keep this window open while using the app.
uv.exe run --locked python -m streamlit run "app.py" --server.address=127.0.0.1 --server.headless=false
if errorlevel 1 goto :launch_error
popd
exit /b 0

:missing_project
echo The project files are missing. Extract the full ZIP before running this file.
goto :failed

:missing_uv
echo uv was not found on PATH. Install uv and reopen this launcher.
echo Windows installation: winget install --id=astral-sh.uv -e
goto :failed

:launch_error
echo Unable to start the monitoring tool. See the error above.

:failed
popd
pause
exit /b 1

:location_error
echo Unable to open the project folder.
pause
exit /b 1
