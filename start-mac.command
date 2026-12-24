#!/bin/sh
set -eu
cd "$(dirname "$0")"
export SAM_DEVICE=cpu
if ! curl -fsS http://127.0.0.1:8001/api/system 2>/dev/null | grep -q '"vace_warning"'; then
  (for i in $(seq 1 45); do
     if curl -fsS http://127.0.0.1:8001/api/system 2>/dev/null | grep -q '"vace_warning"'; then
       open http://127.0.0.1:8001
       exit
     fi
     sleep 1
   done) &
  exec .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
fi
open http://127.0.0.1:8001
