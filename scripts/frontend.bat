@echo off
setlocal EnableExtensions
cd /d "%~dp0..\frontend"
set "npm_config_registry=https://registry.npmjs.org/"
where npm.cmd >nul 2>nul
if errorlevel 1 goto pnpm
if /i "%~1"=="install" call npm.cmd install --no-audit --no-fund
if errorlevel 1 exit /b 1
call npm.cmd run build
exit /b %errorlevel%
:pnpm
where pnpm.cmd >nul 2>nul
if errorlevel 1 goto bundled
if /i "%~1"=="install" call pnpm.cmd install --frozen-lockfile --store-dir ../.runtime/store
if errorlevel 1 exit /b 1
call pnpm.cmd run build
exit /b %errorlevel%
:bundled
set "RUNTIME=D:\deepseek\resources\runtime\primary-runtime\dependencies"
if not exist "%RUNTIME%\node\bin\node.exe" exit /b 1
if not exist "%RUNTIME%\pnpm\bin\pnpm.cjs" exit /b 1
set "PATH=%RUNTIME%\node\bin;%PATH%"
if /i not "%~1"=="install" goto buildbundled
node "%RUNTIME%\pnpm\bin\pnpm.cjs" install --frozen-lockfile --store-dir ../.runtime/store
if errorlevel 1 exit /b 1
:buildbundled
node "%RUNTIME%\pnpm\bin\pnpm.cjs" run build
exit /b %errorlevel%
