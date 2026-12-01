@echo off
setlocal
cd /d "%~dp0" || exit /b 2
set "PINNED=4560d03793482ef367294cfbd86a4df8d5679e72"
set "PATCH=%CD%\patches\strata-v0.2.23-hy4-tunnel.patch"
set "SRC=%CD%\upstream"
for /f %%H in ('git -C "%SRC%" rev-parse HEAD') do set "UPSTREAM_HEAD=%%H"
if /i not "%UPSTREAM_HEAD%"=="%PINNED%" (echo Expected Strata v0.2.23 at upstream, commit %PINNED%. & exit /b 2)
git -C "%SRC%" apply --reverse --check "%PATCH%" >nul 2>nul
if errorlevel 1 (
    git -C "%SRC%" apply --check "%PATCH%" || exit /b 1
    git -C "%SRC%" apply "%PATCH%" || exit /b 1
)
if /i "%~1"=="check-patch" exit /b 0
for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%V"
if not defined VSROOT (echo Visual Studio C++ Build Tools not found. & exit /b 2)
call "%VSROOT%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul || exit /b 1
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvcc.exe >nul 2>nul || (echo Set CUDA_PATH to your CUDA 13 or later Toolkit. & exit /b 2)
set "PATH=%ProgramFiles%\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
set "ARCH=86-real;120-real"
set "BUILD=%CD%\artifacts\hy4-engine"
cmake -S "%SRC%\engine\src\hy4flash\run" -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=%ARCH%" "-DSTRATA_TUNNEL_DIR=%CD%" || exit /b 1
cmake --build "%BUILD%" --target strata-hy4 --parallel 4
exit /b %ERRORLEVEL%
