@echo off
rem Build the Windows head: the Strata v0.2.24 tunnel worker (CUDA, default sm_86 = RTX 30-series) and the
rem Strata-Tunnel bridge. Run from anywhere; it builds inside this checkout.
rem
rem   scripts\build-windows-head.cmd
rem
rem Needs: Git for Windows, Visual Studio 2022 Build Tools with the C++ workload (found with vswhere, or run this
rem from an "x64 Native Tools" prompt), and CUDA 12.9 (scripts\get-cuda-12.9.ps1).
rem Overrides: CUDA_DIR (default C:\CUDA-12.9), ARCH (default 86; 75 = RTX 20, 89 = RTX 40), JOBS (default 3).
rem Outputs: build\strata.exe (head.engine) and build-bridge\strata_bridge.exe (head.bridge).
setlocal EnableExtensions
set "STRATA_0224=70ac2f24647cbd6c645de9e8916ea30435aa9f86"
if not defined CUDA_DIR set "CUDA_DIR=C:\CUDA-12.9"
if not defined ARCH set "ARCH=86"
if not defined JOBS set "JOBS=3"
pushd "%~dp0.." || exit /b 1
set "REPO=%CD%"

echo == Toolchain
where git >nul 2>nul || (echo missing: git - install Git for Windows & goto fail)
if not exist "%CUDA_DIR%\bin\nvcc.exe" (echo missing: %CUDA_DIR%\bin\nvcc.exe - run scripts\get-cuda-12.9.ps1 & goto fail)
if defined VSCMD_VER goto have_vs
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo missing: Visual Studio 2022 Build Tools & goto fail)
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (echo missing: the C++ build tools workload in Visual Studio 2022 & goto fail)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || goto fail
:have_vs
where cmake >nul 2>nul || (echo missing: cmake - add the "C++ CMake tools for Windows" component & goto fail)
cl 2>&1 | findstr /C:"Version"
cmake --version | findstr /C:"version"
"%CUDA_DIR%\bin\nvcc.exe" --version | findstr /C:"release"

echo == Strata v0.2.24 source + worker patch
if not exist upstream\.git (
    git -c core.autocrlf=false clone --depth 1 --branch v0.2.24 https://github.com/Niko1221/Strata.git upstream || goto fail
)
for /f %%h in ('git -C upstream rev-parse HEAD') do set "UPSTREAM_HEAD=%%h"
if not "%UPSTREAM_HEAD%"=="%STRATA_0224%" (echo upstream is not at %STRATA_0224% & goto fail)
git -C upstream apply --recount --reverse --check "%REPO%\patches\strata-v0.2.24-worker.patch" 2>nul && (
    echo already applied: strata-v0.2.24-worker.patch
) || (
    git -C upstream apply --recount "%REPO%\patches\strata-v0.2.24-worker.patch" || goto fail
)

echo == Strata v0.2.24 tunnel worker, sm_%ARCH%
rem quoted so a checkout path with spaces (e.g. C:\Users\First Last) stays one include directory
set CL=/DSTRATA_TUNNEL_WORKER "/I%REPO%"
cmake -S upstream\engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_BUILD_POLY=OFF -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=%ARCH% ^
  "-DCMAKE_PROJECT_INCLUDE=%REPO%\tunnel-worker-build.cmake" "-DCMAKE_CUDA_COMPILER=%CUDA_DIR%\bin\nvcc.exe" || goto fail
cmake --build build --target strata -j %JOBS% || goto fail
set "CL="

echo == Strata-Tunnel bridge
cmake -S . -B build-bridge -G Ninja -DCMAKE_BUILD_TYPE=Release || goto fail
cmake --build build-bridge --target strata_bridge strata_bridge_probe || goto fail
ctest --test-dir build-bridge --output-on-failure || goto fail

echo == Done
certutil -hashfile build\strata.exe SHA256 | findstr /v ":"
certutil -hashfile build-bridge\strata_bridge.exe SHA256 | findstr /v ":"
popd
exit /b 0
:fail
echo BUILD FAILED
popd
exit /b 1
