@echo off
setlocal
pushd "%~dp0" || exit /b 1
python -X utf8 -u "%~dp0serve-qwen-dual.py" %*
set "TUNNEL_EXIT=%ERRORLEVEL%"
popd
exit /b %TUNNEL_EXIT%
