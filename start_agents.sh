#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
python3 server.py --port 8001 --instance A >logs/agent_a.log 2>&1 &
a=$!
python3 server.py --port 8002 --instance B >logs/agent_b.log 2>&1 &
b=$!
trap 'kill "$a" "$b" 2>/dev/null || true' EXIT INT TERM
printf 'Agent A PID=%s port=8001\nAgent B PID=%s port=8002\n' "$a" "$b"
wait -n "$a" "$b"
