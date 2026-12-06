@echo off
rem Builds a stand-alone program folder:  dist\Hypersponge\Hypersponge.exe
rem (copy the whole dist\Hypersponge folder anywhere - no Python needed there).
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo uv not found - run "Install Hypersponge.bat" first.
        pause
        exit /b 1
    )
)
echo Building Hypersponge.exe (takes 1-3 minutes) ...
uv run --with "pyinstaller>=6.10" pyinstaller packaging\hypersponge.spec --noconfirm --clean --distpath dist --workpath build
if errorlevel 1 (
    echo Build failed.
    pause
    exit /b 1
)
echo.
echo Built: %~dp0dist\Hypersponge\Hypersponge.exe
explorer "%~dp0dist\Hypersponge"
