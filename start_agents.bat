@echo off
cd /d "%~dp0"
start "Agent A - 8001" python server.py --port 8001 --instance A
start "Agent B - 8002" python server.py --port 8002 --instance B
