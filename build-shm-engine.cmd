@echo off
setlocal
if /i not "%CD%\"=="%~dp0" (echo Run from %~dp0 & exit /b 2)
set "PINNED=b28ca95e3e6847f2d5e317994f253b66716deeaa"
if /i "%~1"=="check-patches" goto :check_patches
set "CUDA_ARCH=120-real"
set "ENGINE_BUILD=artifacts\shm-engine"
if /i "%~1"=="sm86" (
	set "CUDA_ARCH=86-real"
	set "ENGINE_BUILD=artifacts\shm-engine-sm86"
)
set "VSCMD_START_DIR=%CD%"
for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%V"
if not defined VSROOT (echo Visual Studio C++ Build Tools not found & exit /b 2)
call "%VSROOT%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b 1
if not defined CUDA_PATH if exist "D:\WorkSpace\LocalLlama\runtime\cuda-13.0.1\bin\nvcc.exe" set "CUDA_PATH=D:\WorkSpace\LocalLlama\runtime\cuda-13.0.1"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvcc.exe >nul 2>nul
if errorlevel 1 (echo CUDA compiler not found. Set CUDA_PATH to a CUDA Toolkit with %CUDA_ARCH% support. & exit /b 2)
set "PATH=%ProgramFiles%\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
if /i not "%~1"=="configure" if /i not "%~1"=="sm86" (
	cmake -S . -B artifacts\shm-tools -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
	cmake --build artifacts\shm-tools --target strata_bridge strata_bridge_probe || exit /b 1
	ctest --test-dir artifacts\shm-tools --output-on-failure || exit /b 1
)
if /i "%~1"=="bridge-check" exit /b 0
for /f %%H in ('git -C upstream rev-parse HEAD') do set "UPSTREAM_HEAD=%%H"
if /i not "%UPSTREAM_HEAD%"=="%PINNED%" (echo Expected the Strata v0.2.22 checkout & exit /b 2)
for %%P in (strata-v0.2.22-shm.patch strata-v0.2.22-shm-cache.patch strata-v0.2.22-shm-memory.patch strata-v0.2.22-lan-experts.patch) do call :apply_patch "%CD%\patches\%%P" || exit /b 1
set "CL=/DSTRATA_TUNNEL_WORKER /DSTRATA_TUNNEL_EXPERT_LAN %CL%"
set "INCLUDE=%CD%;%INCLUDE%"
cmake -S upstream\engine -B "%ENGINE_BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON
if errorlevel 1 exit /b 1
if /i "%~1"=="configure" exit /b 0
cmake --build "%ENGINE_BUILD%" --target strata --parallel 4
exit /b %ERRORLEVEL%

:apply_patch
git -C upstream apply --reverse --check --recount "%~1" >nul 2>nul
if not errorlevel 1 exit /b 0
git -C upstream apply --check --recount "%~1" || exit /b 1
git -C upstream apply --recount "%~1"
exit /b %ERRORLEVEL%

:check_patches
set "CHECKDIR=%CD%\artifacts\patch-check-%RANDOM%-%RANDOM%"
if exist "%CHECKDIR%" exit /b 2
mkdir "%CHECKDIR%" || exit /b 1
set "GIT_INDEX_FILE=%CHECKDIR%\temp-index"
git -C upstream read-tree %PINNED% || exit /b 1
git -C upstream checkout-index --prefix="%CHECKDIR:\=/%/" -- engine/src/program/generate.cpp engine/src/core/expert_source.cpp || exit /b 1
for %%P in (strata-v0.2.22-shm.patch strata-v0.2.22-shm-cache.patch strata-v0.2.22-shm-memory.patch strata-v0.2.22-lan-experts.patch) do (
	git -C "%CHECKDIR%" --git-dir="%CD%\upstream\.git" --work-tree="%CHECKDIR%" apply --recount "%CD%\patches\%%P" || exit /b 1
)
for /f %%H in ('git -C upstream hash-object --path=engine/src/program/generate.cpp "%CHECKDIR%\engine\src\program\generate.cpp"') do set "FRESH_HASH=%%H"
for /f %%H in ('git -C upstream hash-object --path=engine/src/program/generate.cpp engine/src/program/generate.cpp') do set "BUILD_HASH=%%H"
if not defined FRESH_HASH exit /b 1
if not "%FRESH_HASH%"=="%BUILD_HASH%" (echo Replayed source differs from the built source: %CHECKDIR% & exit /b 1)
for /f %%H in ('git -C upstream hash-object --path=engine/src/core/expert_source.cpp "%CHECKDIR%\engine\src\core\expert_source.cpp"') do set "FRESH_EXPERT_HASH=%%H"
for /f %%H in ('git -C upstream hash-object --path=engine/src/core/expert_source.cpp engine/src/core/expert_source.cpp') do set "BUILD_EXPERT_HASH=%%H"
if not defined FRESH_EXPERT_HASH exit /b 1
if not defined BUILD_EXPERT_HASH exit /b 1
if /i not "%FRESH_EXPERT_HASH%"=="%BUILD_EXPERT_HASH%" (echo Replayed expert source differs from the built source: %CHECKDIR% & exit /b 1)
echo PASS: the v0.2.22 patches reproduce the worker and expert sources
exit /b 0
