@echo off
cd /d "%~dp0"
title DCT LINK Launcher
echo Demarrage de DCT LINK...

start "Receiver" cmd /k "cd /d "%~dp0" && python receiver_node.py"
timeout /t 2 /nobreak >nul

start "API Bridge" cmd /k "cd /d "%~dp0" && python api_bridge.py"
timeout /t 2 /nobreak >nul

start "React Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"
timeout /t 3 /nobreak >nul

start http://localhost:5173
exit
